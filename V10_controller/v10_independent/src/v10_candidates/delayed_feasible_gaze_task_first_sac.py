"""Frozen-B gaze controller with learned absolute delayed task feasibility."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .continuous_task_first import TaskMode
from .continuous_task_first_sac import (
    ContinuousPolicyDecision,
    ContinuousTaskFirstBatch,
    _critic_last_values,
)
from .gaze_processor_task_first_sac import _split_observation
from .paired_gaze_causal_task_first_sac import (
    DevicePairedGazeCausalTaskFirstSAC,
)
from .recurrent_sac import RecurrentTwinCritic


DELAYED_HORIZON_STEPS = 40
TASK_TOLERANCE_M = 0.020
GRID_POINTS = 65


def absolute_delayed_tracking_exceedance(
    tracking_errors_m: np.ndarray,
    *,
    tolerance_m: float = TASK_TOLERANCE_M,
) -> float:
    """Largest normalized task exceedance in one complete delayed horizon."""

    errors = np.asarray(tracking_errors_m, dtype=np.float64)
    if errors.shape != (DELAYED_HORIZON_STEPS,):
        raise ValueError(
            f"delayed feasibility requires {DELAYED_HORIZON_STEPS} errors"
        )
    if tolerance_m <= 0.0 or not np.isfinite(tolerance_m):
        raise ValueError("task tolerance must be finite and positive")
    if not np.isfinite(errors).all():
        raise ValueError("delayed tracking errors must be finite")
    return float(np.max(errors - tolerance_m) / tolerance_m)


@dataclass(frozen=True)
class DelayedFeasiblePolicyDecision(ContinuousPolicyDecision):
    base_B_normalized_target: float
    base_B_residual_target: float
    delayed_feasibility_first: float | None
    delayed_feasibility_second: float | None
    delayed_feasibility_conservative: float | None
    processed_gaze_present: bool
    B_fallback_used: bool
    short_feasible_candidate_count: int
    delayed_feasible_candidate_count: int
    causally_beneficial_candidate_count: int
    delayed_fallback_reason: str


@dataclass(frozen=True)
class DelayedFeasibilityUpdate:
    loss: float
    prediction_mean: float
    target_mean: float
    absolute_error_mean: float
    twin_gap_mean: float
    all_finite: bool


class DeviceDelayedFeasibleGazeTaskFirstSAC(
    DevicePairedGazeCausalTaskFirstSAC
):
    """Current causal A plus an A-only delayed task-admissibility mask."""

    def __init__(
        self,
        *,
        base_training_state: dict[str, Any],
        action_contract: Any,
        seed: int,
        gamma: float,
        learning_rate: float = 3e-4,
        hidden_dim: int = 48,
        adapter_hidden_dim: int = 32,
        delayed_hidden_dim: int = 32,
        device: str = "cuda",
    ) -> None:
        super().__init__(
            base_training_state=base_training_state,
            action_contract=action_contract,
            seed=seed,
            gamma=gamma,
            learning_rate=learning_rate,
            hidden_dim=hidden_dim,
            adapter_hidden_dim=adapter_hidden_dim,
            device=device,
        )
        self.delayed_hidden_dim = int(delayed_hidden_dim)
        self.delayed_feasibility_critics = RecurrentTwinCritic(
            13,
            1,
            hidden_dim=self.delayed_hidden_dim,
            head_dim=self.delayed_hidden_dim,
        ).to(self.device)
        self.delayed_optimizer = torch.optim.Adam(
            self.delayed_feasibility_critics.parameters(), lr=learning_rate
        )
        self.delayed_update_count = 0
        self._freeze_parent_path()

    def _freeze_parent_path(self) -> None:
        modules = (
            self.actor,
            self.tracking_critics,
            self.target_tracking_critics,
            self.therapeutic_critics,
            self.target_therapeutic_critics,
        )
        for module in modules:
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def load_causal_state(self, state: dict[str, Any]) -> None:
        """Load and freeze the already trained paired-causal A path."""

        self.therapeutic_critics.load_state_dict(
            state["therapeutic_critics"], strict=True
        )
        if "target_therapeutic_critics" in state:
            self.target_therapeutic_critics.load_state_dict(
                state["target_therapeutic_critics"], strict=True
            )
        self._freeze_parent_path()

    @staticmethod
    def _expanded_histories(
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        valid: torch.Tensor,
        grid_points: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = observations.shape[0]
        grid = torch.linspace(
            -1.0, 1.0, grid_points, device=observations.device
        )
        repeated_observations = observations[:, None].expand(
            -1, grid_points, -1, -1
        ).reshape(
            batch * grid_points,
            observations.shape[1],
            observations.shape[2],
        )
        repeated_previous = previous_actions[:, None].expand(
            -1, grid_points, -1, -1
        ).reshape(batch * grid_points, previous_actions.shape[1], 1)
        repeated_valid = valid[:, None].expand(-1, grid_points, -1).reshape(
            batch * grid_points, valid.shape[1]
        )
        candidate_actions = grid[None, :].expand(batch, -1).reshape(-1, 1)
        return repeated_observations, repeated_previous, repeated_valid, candidate_actions

    @staticmethod
    def _processed_gaze_present(
        observations: torch.Tensor,
        processor: nn.Module,
    ) -> bool:
        gaze, _ = _split_observation(observations)
        processed = processor(gaze)
        return bool(torch.any(processed > 0.0).item())

    @staticmethod
    def _extend_base_decision(
        base: ContinuousPolicyDecision,
        *,
        processed_gaze_present: bool,
        delayed_first: float | None = None,
        delayed_second: float | None = None,
        delayed_conservative: float | None = None,
        selected_normalized: float | None = None,
        selected_residual: float | None = None,
        selection_branch: str | None = None,
        fallback: bool = True,
        short_feasible_count: int = 0,
        delayed_feasible_count: int = 0,
        causally_beneficial_count: int = 0,
        fallback_reason: str = "base_path_bypass",
    ) -> DelayedFeasiblePolicyDecision:
        values = asdict(base)
        values.update(
            {
                "selected_normalized_target": (
                    base.selected_normalized_target
                    if selected_normalized is None
                    else float(selected_normalized)
                ),
                "selected_residual_target": (
                    base.selected_residual_target
                    if selected_residual is None
                    else float(selected_residual)
                ),
                "selection_branch": (
                    base.selection_branch
                    if selection_branch is None
                    else selection_branch
                ),
                "base_B_normalized_target": base.selected_normalized_target,
                "base_B_residual_target": base.selected_residual_target,
                "delayed_feasibility_first": delayed_first,
                "delayed_feasibility_second": delayed_second,
                "delayed_feasibility_conservative": delayed_conservative,
                "processed_gaze_present": bool(processed_gaze_present),
                "B_fallback_used": bool(fallback),
                "short_feasible_candidate_count": int(short_feasible_count),
                "delayed_feasible_candidate_count": int(delayed_feasible_count),
                "causally_beneficial_candidate_count": int(
                    causally_beneficial_count
                ),
                "delayed_fallback_reason": str(fallback_reason),
            }
        )
        return DelayedFeasiblePolicyDecision(**values)

    def _decide_from_tensors(
        self,
        obs: torch.Tensor,
        previous: torch.Tensor,
        mask: torch.Tensor,
        *,
        mode: TaskMode,
        current_applied_residual: float,
        deterministic: bool,
    ) -> DelayedFeasiblePolicyDecision:
        # Removing gaze from A structurally recovers the complete B decision.
        zero_gaze = obs.clone()
        zero_gaze[..., 0] = 0.0
        base = super()._decide_from_tensors(
            zero_gaze,
            previous,
            mask,
            mode=mode,
            current_applied_residual=current_applied_residual,
            deterministic=deterministic,
        )
        processed = self._processed_gaze_present(
            obs, self.therapeutic_critics.first.adapter.processor
        )
        if (
            not processed
            or mode is not TaskMode.THERAPY
            or base.selection_branch != "qualified_continuous_actor"
        ):
            return self._extend_base_decision(
                base,
                processed_gaze_present=processed,
                fallback=True,
                fallback_reason=(
                    "normal_gaze"
                    if not processed
                    else "nontherapy_or_base_task_override"
                ),
            )

        with torch.no_grad():
            expanded = self._expanded_histories(
                obs, previous, mask, GRID_POINTS
            )
            repeated_obs, repeated_previous, repeated_valid, actions = expanded
            short_first, short_second = _critic_last_values(
                self.tracking_critics,
                repeated_obs,
                repeated_previous,
                repeated_valid,
                actions,
            )
            delayed_first, delayed_second = _critic_last_values(
                self.delayed_feasibility_critics,
                repeated_obs,
                repeated_previous,
                repeated_valid,
                actions,
            )
            therapy_first, therapy_second = _critic_last_values(
                self.therapeutic_critics,
                repeated_obs,
                repeated_previous,
                repeated_valid,
                actions,
            )
            short = torch.maximum(short_first, short_second)
            delayed = torch.maximum(delayed_first, delayed_second)
            therapy = torch.minimum(therapy_first, therapy_second)
            grid = actions[:, 0]
            reduction = grid <= base.selected_normalized_target + 1e-7
            admissible = (short <= 0.0) & (delayed <= 0.0) & reduction
            short_feasible_count = int(torch.sum(short <= 0.0).item())
            delayed_feasible_count = int(torch.sum(admissible).item())

            base_action = torch.tensor(
                [[base.selected_normalized_target]],
                dtype=obs.dtype,
                device=obs.device,
            )
            base_first, base_second = _critic_last_values(
                self.therapeutic_critics,
                obs,
                previous,
                mask,
                base_action,
            )
            base_therapy = torch.minimum(base_first, base_second)[0]
            if not bool(torch.any(admissible).item()):
                return self._extend_base_decision(
                    base,
                    processed_gaze_present=True,
                    fallback=True,
                    short_feasible_count=short_feasible_count,
                    delayed_feasible_count=delayed_feasible_count,
                    fallback_reason="no_delayed_feasible_reduction",
                )
            masked = torch.where(
                admissible, therapy, torch.full_like(therapy, -torch.inf)
            )
            index = int(torch.argmax(masked).item())
            beneficial_count = int(torch.sum(admissible & (therapy > base_therapy)).item())
            if not bool(masked[index] > base_therapy):
                return self._extend_base_decision(
                    base,
                    processed_gaze_present=True,
                    fallback=True,
                    short_feasible_count=short_feasible_count,
                    delayed_feasible_count=delayed_feasible_count,
                    causally_beneficial_count=beneficial_count,
                    fallback_reason="no_positive_causal_benefit",
                )
            selected_normalized = float(grid[index].item())
            selected_residual = float(
                self.action_contract.normalized_to_residual(
                    [selected_normalized]
                )[0]
            )
            return self._extend_base_decision(
                base,
                processed_gaze_present=True,
                delayed_first=float(delayed_first[index].item()),
                delayed_second=float(delayed_second[index].item()),
                delayed_conservative=float(delayed[index].item()),
                selected_normalized=selected_normalized,
                selected_residual=selected_residual,
                selection_branch="qualified_delayed_feasible_gaze_candidate",
                fallback=False,
                short_feasible_count=short_feasible_count,
                delayed_feasible_count=delayed_feasible_count,
                causally_beneficial_count=beneficial_count,
                fallback_reason="selected_processed_gaze_reduction",
            )

    def update_delayed_feasibility(
        self, batch: ContinuousTaskFirstBatch
    ) -> DelayedFeasibilityUpdate:
        data = batch.tensors(self.device)
        first, second = _critic_last_values(
            self.delayed_feasibility_critics,
            data["observations"],
            data["previous_actions"],
            data["valid"],
            data["actions"],
        )
        target = data["tracking_signed_margins"]
        loss = 0.5 * (
            F.smooth_l1_loss(first, target)
            + F.smooth_l1_loss(second, target)
        )
        self.delayed_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.delayed_feasibility_critics.parameters(), 10.0
        )
        self.delayed_optimizer.step()
        self.delayed_update_count += 1
        prediction = torch.maximum(first.detach(), second.detach())
        values = (loss.detach(), prediction, target)
        all_finite = all(bool(torch.isfinite(value).all()) for value in values)
        all_finite &= all(
            bool(torch.isfinite(parameter).all())
            for parameter in self.delayed_feasibility_critics.parameters()
        )
        return DelayedFeasibilityUpdate(
            loss=float(loss.detach()),
            prediction_mean=float(prediction.mean()),
            target_mean=float(target.mean()),
            absolute_error_mean=float(torch.mean(torch.abs(prediction - target))),
            twin_gap_mean=float(torch.mean(torch.abs(first.detach() - second.detach()))),
            all_finite=bool(all_finite),
        )

    def load_inference_state(self, state: dict[str, Any]) -> None:
        self.load_causal_state(state)
        self.delayed_feasibility_critics.load_state_dict(
            state["delayed_feasibility_critics"], strict=True
        )
        self.delayed_feasibility_critics.eval()

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state.update(
            {
                "delayed_feasibility_critics": copy.deepcopy(
                    self.delayed_feasibility_critics.state_dict()
                ),
                "delayed_optimizer": self.delayed_optimizer.state_dict(),
                "delayed_update_count": self.delayed_update_count,
                "delayed_feasibility": {
                    "target": "max_4s_block_median_error_exceedance_over_20mm",
                    "horizon_steps": DELAYED_HORIZON_STEPS,
                    "tolerance_m": TASK_TOLERANCE_M,
                    "hidden_dim": self.delayed_hidden_dim,
                    "normal_gaze_and_nontherapy_bypass": True,
                    "exact_B_fallback": True,
                },
            }
        )
        return state

    def frozen_parent_states(self) -> dict[str, dict[str, torch.Tensor]]:
        states = self.frozen_base_states()
        states["causal_therapeutic_critics"] = copy.deepcopy(
            self.therapeutic_critics.state_dict()
        )
        states["causal_target_therapeutic_critics"] = copy.deepcopy(
            self.target_therapeutic_critics.state_dict()
        )
        return states
