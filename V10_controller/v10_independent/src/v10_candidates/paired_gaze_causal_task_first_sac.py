"""Paired causal-return training for the frozen-B gaze value adapter."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .continuous_task_first import TaskMode
from .continuous_task_first_sac import (
    ContinuousTaskFirstBatch,
    ContinuousTaskFirstSACUpdate,
    MODE_TO_INDEX,
    _critic_last_values,
    _masked_histories,
)
from .learned_gaze_history_task_first_sac import (
    DeviceLearnedGazeHistoryTaskFirstSAC,
)


def paired_discounted_return_difference(
    responsive_rewards: np.ndarray,
    persistent_rewards: np.ndarray,
    *,
    gamma: float,
    horizon_steps: int,
) -> np.ndarray:
    """Return G_responsive-G_persistent for every complete causal horizon."""

    responsive = np.asarray(responsive_rewards, dtype=np.float64)
    persistent = np.asarray(persistent_rewards, dtype=np.float64)
    if responsive.ndim != 1 or persistent.shape != responsive.shape:
        raise ValueError("paired reward sequences must be equal one-dimensional arrays")
    if not np.isfinite(responsive).all() or not np.isfinite(persistent).all():
        raise ValueError("paired reward sequences must be finite")
    if not np.isfinite(gamma) or gamma <= 0.0 or gamma > 1.0:
        raise ValueError("gamma must lie in (0, 1]")
    if horizon_steps <= 0 or horizon_steps >= responsive.size:
        raise ValueError("horizon_steps must leave at least one complete target")
    weights = gamma ** np.arange(horizon_steps, dtype=np.float64)
    differences = responsive - persistent
    return np.asarray(
        [
            float(np.dot(weights, differences[start : start + horizon_steps]))
            for start in range(responsive.size - horizon_steps)
        ],
        dtype=np.float32,
    )


def causal_branch_targets(
    paired_differences: np.ndarray,
    responsive_gaze_history: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign incremental value to responsive history and zero to frozen-B control."""

    differences = np.asarray(paired_differences, dtype=np.float32)
    gaze = np.asarray(responsive_gaze_history, dtype=bool)
    if differences.ndim != 1 or gaze.shape != differences.shape:
        raise ValueError("causal targets and gaze-history mask must be aligned")
    responsive = np.where(gaze, differences, 0.0).astype(np.float32)
    persistent = np.zeros_like(responsive)
    return responsive, persistent


def _adapter_last_values(
    learner: DeviceLearnedGazeHistoryTaskFirstSAC,
    observations: torch.Tensor,
    previous_actions: torch.Tensor,
    valid: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    observations, previous_actions = _masked_histories(
        observations, previous_actions, valid
    )
    if actions.ndim != 2 or actions.shape[-1] != 1:
        raise ValueError("continuous actions must have shape [batch, 1]")
    action_sequence = actions[:, None, :].expand(-1, observations.shape[1], -1)
    first = learner.therapeutic_critics.first.adapter(
        observations, previous_actions, action_sequence
    )
    second = learner.therapeutic_critics.second.adapter(
        observations, previous_actions, action_sequence
    )
    return first[:, -1, 0], second[:, -1, 0]


class DevicePairedGazeCausalTaskFirstSAC(DeviceLearnedGazeHistoryTaskFirstSAC):
    """Fit only A's bounded gaze correction to a paired four-second return."""

    def update(self, batch: ContinuousTaskFirstBatch) -> ContinuousTaskFirstSACUpdate:
        data = batch.tensors(self.device)
        with torch.no_grad():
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

        causal_target = data["therapeutic_rewards"]
        causal_first, causal_second = _adapter_last_values(
            self,
            data["observations"],
            data["previous_actions"],
            data["valid"],
            data["actions"],
        )
        therapeutic_loss = 0.5 * (
            F.smooth_l1_loss(causal_first, causal_target)
            + F.smooth_l1_loss(causal_second, causal_target)
        )
        self.therapeutic_optimizer.zero_grad(set_to_none=True)
        therapeutic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            tuple(self.therapeutic_critics.adapter_parameters()), 10.0
        )
        self.therapeutic_optimizer.step()
        self.update_count += 1

        causal_prediction = torch.minimum(
            causal_first.detach(), causal_second.detach()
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
            & (
                torch.maximum(actor_tracking_first, actor_tracking_second)
                <= 0.0
            )
        )
        zero = therapeutic_loss.detach() * 0.0
        values = (
            tracking_loss,
            therapeutic_loss,
            causal_target,
            causal_prediction,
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
            target_actor_path_fraction=0.0,
            tracking_prediction_mean=float(tracking_prediction.mean()),
            tracking_target_mean=float(tracking_target.mean()),
            tracking_td_absolute_mean=float(
                torch.mean(torch.abs(tracking_prediction - tracking_target))
            ),
            therapeutic_prediction_mean=float(causal_prediction.mean()),
            therapeutic_target_mean=float(causal_target.mean()),
            therapeutic_td_absolute_mean=float(
                torch.mean(torch.abs(causal_prediction - causal_target))
            ),
            tracking_twin_gap_mean=float(
                torch.mean(torch.abs(tracking_first - tracking_second))
            ),
            therapeutic_twin_gap_mean=float(
                torch.mean(torch.abs(causal_first.detach() - causal_second.detach()))
            ),
            all_finite=bool(all_finite),
        )

    def state_dict(self):
        state = super().state_dict()
        state["adapter"] = {
            **state["adapter"],
            "type": "paired_four_second_gaze_causal_return",
            "target": "G_responsive_minus_G_persistent",
            "target_network_or_bootstrap_used": False,
        }
        return state
