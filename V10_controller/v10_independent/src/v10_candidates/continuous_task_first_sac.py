"""Continuous recurrent SAC for the approved task-first AAN mechanism.

Patient identity and simulator-only patient state are deliberately absent from
every network tensor.  Cell identifiers exist only inside the replay sampler so
that each declared virtual-patient process receives exactly the same weight.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v10_bridge.action_contract import ActionContract

from .continuous_task_first import (
    ContinuousTaskFirstNetworks,
    TaskMode,
    select_continuous_task_first_target,
)


MODE_TO_INDEX = {
    TaskMode.RECOVERY: 0,
    TaskMode.CONFIRM: 1,
    TaskMode.THERAPY: 2,
}
INDEX_TO_MODE = {value: key for key, value in MODE_TO_INDEX.items()}


class ContinuousOrderedHistory:
    """Fixed observable history containing raw requested continuous actions."""

    def __init__(self, observation_dim: int, history_steps: int) -> None:
        if observation_dim <= 0 or history_steps <= 0:
            raise ValueError("history dimensions must be positive")
        self.observation_dim = int(observation_dim)
        self.history_steps = int(history_steps)
        self.observations = np.zeros(
            (self.history_steps, self.observation_dim), dtype=np.float32
        )
        self.previous_actions = np.zeros((self.history_steps, 1), dtype=np.float32)
        self.valid = np.zeros(self.history_steps, dtype=np.float32)

    def append(
        self, observation: np.ndarray, previous_requested_action: float | None
    ) -> None:
        value = np.asarray(observation, dtype=np.float32)
        if value.shape != (self.observation_dim,) or not np.isfinite(value).all():
            raise ValueError("observation has the wrong shape or is non-finite")
        action = 0.0 if previous_requested_action is None else float(previous_requested_action)
        if not np.isfinite(action) or action < -1.0 or action > 1.0:
            raise ValueError("previous requested action must lie in [-1, 1]")
        self.observations[:-1] = self.observations[1:]
        self.previous_actions[:-1] = self.previous_actions[1:]
        self.valid[:-1] = self.valid[1:]
        self.observations[-1] = value
        self.previous_actions[-1, 0] = action
        self.valid[-1] = 1.0

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.observations.copy(),
            self.previous_actions.copy(),
            self.valid.copy(),
        )


@dataclass(frozen=True)
class ContinuousTaskFirstBatch:
    observations: np.ndarray
    previous_actions: np.ndarray
    valid: np.ndarray
    actions: np.ndarray
    current_applied_actions: np.ndarray
    next_observations: np.ndarray
    next_previous_actions: np.ndarray
    next_valid: np.ndarray
    next_applied_actions: np.ndarray
    tracking_signed_margins: np.ndarray
    therapeutic_rewards: np.ndarray
    modes: np.ndarray
    next_modes: np.ndarray
    terminated: np.ndarray
    cell_keys: tuple[str, ...]

    def tensors(self, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        floats = (
            "observations",
            "previous_actions",
            "valid",
            "actions",
            "current_applied_actions",
            "next_observations",
            "next_previous_actions",
            "next_valid",
            "next_applied_actions",
            "tracking_signed_margins",
            "therapeutic_rewards",
            "terminated",
        )
        result = {
            name: torch.as_tensor(
                getattr(self, name), dtype=torch.float32, device=device
            )
            for name in floats
        }
        result["modes"] = torch.as_tensor(
            self.modes, dtype=torch.long, device=device
        )
        result["next_modes"] = torch.as_tensor(
            self.next_modes, dtype=torch.long, device=device
        )
        return result


class EqualCellContinuousReplay:
    """Transition replay with a mandatory equal-per-cell sampler."""

    def __init__(
        self,
        observation_dim: int,
        history_steps: int,
        declared_cells: Sequence[str],
        *,
        capacity: int,
        seed: int,
    ) -> None:
        cells = tuple(str(value) for value in declared_cells)
        if observation_dim <= 0 or history_steps <= 0 or capacity <= 0:
            raise ValueError("replay dimensions and capacity must be positive")
        if not cells or len(cells) != len(set(cells)):
            raise ValueError("declared replay cells must be unique and non-empty")
        self.observation_dim = int(observation_dim)
        self.history_steps = int(history_steps)
        self.declared_cells = cells
        self.capacity = int(capacity)
        self._rng = np.random.default_rng(seed)
        self._cursor = 0
        self._size = 0
        h = (capacity, history_steps)
        self.observations = np.zeros((*h, observation_dim), dtype=np.float32)
        self.previous_actions = np.zeros((*h, 1), dtype=np.float32)
        self.valid = np.zeros(h, dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.float32)
        self.current_applied_actions = np.zeros((capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((*h, observation_dim), dtype=np.float32)
        self.next_previous_actions = np.zeros((*h, 1), dtype=np.float32)
        self.next_valid = np.zeros(h, dtype=np.float32)
        self.next_applied_actions = np.zeros((capacity, 1), dtype=np.float32)
        self.tracking_signed_margins = np.zeros(capacity, dtype=np.float32)
        self.therapeutic_rewards = np.zeros(capacity, dtype=np.float32)
        self.modes = np.zeros(capacity, dtype=np.int64)
        self.next_modes = np.zeros(capacity, dtype=np.int64)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.cell_keys = np.full(capacity, "", dtype=object)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        *,
        observations: np.ndarray,
        previous_actions: np.ndarray,
        valid: np.ndarray,
        action: float,
        current_applied_action: float,
        next_observations: np.ndarray,
        next_previous_actions: np.ndarray,
        next_valid: np.ndarray,
        next_applied_action: float,
        tracking_signed_margin: float,
        therapeutic_reward: float,
        mode: TaskMode,
        next_mode: TaskMode,
        terminated: bool,
        cell_key: str,
    ) -> None:
        if cell_key not in self.declared_cells:
            raise ValueError("transition cell is not declared")
        arrays = {
            "observations": np.asarray(observations, dtype=np.float32),
            "previous_actions": np.asarray(previous_actions, dtype=np.float32),
            "valid": np.asarray(valid, dtype=np.float32),
            "next_observations": np.asarray(next_observations, dtype=np.float32),
            "next_previous_actions": np.asarray(next_previous_actions, dtype=np.float32),
            "next_valid": np.asarray(next_valid, dtype=np.float32),
        }
        expected_history = (self.history_steps,)
        if arrays["observations"].shape != (self.history_steps, self.observation_dim):
            raise ValueError("observation history has the wrong shape")
        if arrays["next_observations"].shape != (
            self.history_steps,
            self.observation_dim,
        ):
            raise ValueError("next observation history has the wrong shape")
        for name in ("previous_actions", "next_previous_actions"):
            if arrays[name].shape != (self.history_steps, 1):
                raise ValueError(f"{name} has the wrong shape")
        for name in ("valid", "next_valid"):
            if arrays[name].shape != expected_history:
                raise ValueError(f"{name} has the wrong shape")
        scalars = np.asarray(
            [
                action,
                current_applied_action,
                next_applied_action,
                tracking_signed_margin,
                therapeutic_reward,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(scalars).all() or not all(
            np.isfinite(value).all() for value in arrays.values()
        ):
            raise ValueError("replay transition contains a non-finite value")
        if np.any(np.abs(scalars[:3]) > 1.0 + 1e-7):
            raise ValueError("normalized replay actions must lie in [-1, 1]")

        index = self._cursor
        for name, value in arrays.items():
            getattr(self, name)[index] = value
        self.actions[index, 0] = float(action)
        self.current_applied_actions[index, 0] = float(current_applied_action)
        self.next_applied_actions[index, 0] = float(next_applied_action)
        self.tracking_signed_margins[index] = float(tracking_signed_margin)
        self.therapeutic_rewards[index] = float(therapeutic_reward)
        self.modes[index] = MODE_TO_INDEX[mode]
        self.next_modes[index] = MODE_TO_INDEX[next_mode]
        self.terminated[index] = float(bool(terminated))
        self.cell_keys[index] = cell_key
        self._cursor = (self._cursor + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def counts_by_cell(self) -> dict[str, int]:
        return {
            cell: int(np.sum(self.cell_keys[: self._size] == cell))
            for cell in self.declared_cells
        }

    def sample_equal(self, per_cell: int) -> ContinuousTaskFirstBatch:
        if per_cell <= 0:
            raise ValueError("per-cell sample count must be positive")
        chosen: list[int] = []
        sampled_cells: list[str] = []
        for cell in self.declared_cells:
            eligible = np.flatnonzero(self.cell_keys[: self._size] == cell)
            if not len(eligible):
                raise ValueError(f"replay cell has no transitions: {cell}")
            cell_indices = self._rng.choice(eligible, size=per_cell, replace=True)
            chosen.extend(int(value) for value in cell_indices)
            sampled_cells.extend([cell] * per_cell)
        order = self._rng.permutation(len(chosen))
        indices = np.asarray(chosen, dtype=np.int64)[order]
        cell_tuple = tuple(sampled_cells[int(value)] for value in order)
        return ContinuousTaskFirstBatch(
            observations=self.observations[indices].copy(),
            previous_actions=self.previous_actions[indices].copy(),
            valid=self.valid[indices].copy(),
            actions=self.actions[indices].copy(),
            current_applied_actions=self.current_applied_actions[indices].copy(),
            next_observations=self.next_observations[indices].copy(),
            next_previous_actions=self.next_previous_actions[indices].copy(),
            next_valid=self.next_valid[indices].copy(),
            next_applied_actions=self.next_applied_actions[indices].copy(),
            tracking_signed_margins=self.tracking_signed_margins[indices].copy(),
            therapeutic_rewards=self.therapeutic_rewards[indices].copy(),
            modes=self.modes[indices].copy(),
            next_modes=self.next_modes[indices].copy(),
            terminated=self.terminated[indices].copy(),
            cell_keys=cell_tuple,
        )


def qualified_block_therapeutic_reward(
    *,
    block_median_error_m: float,
    patient_support_impulse_n_s: float,
    robot_support_impulse_n_s: float,
    executed_residual: float,
    previous_executed_residual: float,
    tolerance_m: float = 0.020,
) -> tuple[float, dict[str, float]]:
    """Approved qualified-block gate for the therapeutic objective."""

    values = np.asarray(
        [
            block_median_error_m,
            patient_support_impulse_n_s,
            robot_support_impulse_n_s,
            executed_residual,
            previous_executed_residual,
            tolerance_m,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(values).all() or tolerance_m <= 0.0:
        raise ValueError("therapeutic reward inputs must be finite")
    qualified = float(block_median_error_m <= tolerance_m)
    support = (patient_support_impulse_n_s - robot_support_impulse_n_s) / 7.5
    smoothness = -0.1 * abs(executed_residual - previous_executed_residual)
    total = qualified * (support + smoothness)
    return float(total), {
        "qualified_gate": qualified,
        "patient_minus_robot_support": float(qualified * support),
        "applied_action_change": float(qualified * smoothness),
    }


@dataclass(frozen=True)
class RecoverySearchResult:
    actions: torch.Tensor
    conservative_values: torch.Tensor
    grid_indices: torch.Tensor
    refined: torch.Tensor


@dataclass(frozen=True)
class TaskFirstCandidateSearchResult:
    actions: torch.Tensor
    tracking_values: torch.Tensor
    therapeutic_values: torch.Tensor
    feasible: torch.Tensor
    grid_indices: torch.Tensor


def _masked_histories(
    observations: torch.Tensor,
    previous_actions: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = valid.unsqueeze(-1)
    return observations * mask, previous_actions * mask


def _critic_last_values(
    critics: nn.Module,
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
    first, second = critics(observations, previous_actions, action_sequence)
    return first[:, -1, 0], second[:, -1, 0]


def continuous_recovery_search(
    critics: nn.Module,
    observations: torch.Tensor,
    previous_actions: torch.Tensor,
    valid: torch.Tensor,
    *,
    grid_points: int = 65,
) -> RecoverySearchResult:
    """Minimize conservative tracking margin on a continuous 1-D interval."""

    if grid_points != 65:
        raise ValueError("the approved recovery search uses exactly 65 grid points")
    batch = observations.shape[0]
    grid = torch.linspace(-1.0, 1.0, grid_points, device=observations.device)
    repeated_observations = observations[:, None].expand(
        -1, grid_points, -1, -1
    ).reshape(batch * grid_points, observations.shape[1], observations.shape[2])
    repeated_previous = previous_actions[:, None].expand(
        -1, grid_points, -1, -1
    ).reshape(batch * grid_points, previous_actions.shape[1], 1)
    repeated_valid = valid[:, None].expand(-1, grid_points, -1).reshape(
        batch * grid_points, valid.shape[1]
    )
    candidate_actions = grid[None, :].expand(batch, -1).reshape(-1, 1)
    first, second = _critic_last_values(
        critics,
        repeated_observations,
        repeated_previous,
        repeated_valid,
        candidate_actions,
    )
    conservative = torch.maximum(first, second).reshape(batch, grid_points)
    indices = torch.argmin(conservative, dim=1)
    rows = torch.arange(batch, device=observations.device)
    selected_actions = grid[indices].clone()
    selected_values = conservative[rows, indices].clone()
    refined = torch.zeros(batch, dtype=torch.bool, device=observations.device)

    interior = (indices > 0) & (indices < grid_points - 1)
    if bool(torch.any(interior)):
        interior_rows = rows[interior]
        interior_indices = indices[interior]
        y_left = conservative[interior_rows, interior_indices - 1]
        y_mid = conservative[interior_rows, interior_indices]
        y_right = conservative[interior_rows, interior_indices + 1]
        denominator = y_left - 2.0 * y_mid + y_right
        spacing = float(2.0 / (grid_points - 1))
        safe = denominator > 1e-12
        vertex = grid[interior_indices] + 0.5 * spacing * (
            y_left - y_right
        ) / torch.where(safe, denominator, torch.ones_like(denominator))
        bracketed = safe & (vertex >= grid[interior_indices - 1]) & (
            vertex <= grid[interior_indices + 1]
        )
        if bool(torch.any(bracketed)):
            candidate_rows = interior_rows[bracketed]
            candidate_vertex = vertex[bracketed, None]
            candidate_first, candidate_second = _critic_last_values(
                critics,
                observations[candidate_rows],
                previous_actions[candidate_rows],
                valid[candidate_rows],
                candidate_vertex,
            )
            candidate_values = torch.maximum(candidate_first, candidate_second)
            improves = candidate_values < selected_values[candidate_rows]
            accepted_rows = candidate_rows[improves]
            if len(accepted_rows):
                selected_actions[accepted_rows] = candidate_vertex[improves, 0]
                selected_values[accepted_rows] = candidate_values[improves]
                refined[accepted_rows] = True
    return RecoverySearchResult(
        actions=selected_actions[:, None],
        conservative_values=selected_values,
        grid_indices=indices,
        refined=refined,
    )


def continuous_task_first_candidate_search(
    tracking_critics: nn.Module,
    therapeutic_critics: nn.Module,
    observations: torch.Tensor,
    previous_actions: torch.Tensor,
    valid: torch.Tensor,
    *,
    grid_points: int = 65,
) -> TaskFirstCandidateSearchResult:
    """Choose the therapeutic-best task-admissible action on the dense grid."""

    if grid_points != 65:
        raise ValueError("the approved task-first search uses exactly 65 grid points")
    batch = observations.shape[0]
    grid = torch.linspace(-1.0, 1.0, grid_points, device=observations.device)
    repeated_observations = observations[:, None].expand(
        -1, grid_points, -1, -1
    ).reshape(batch * grid_points, observations.shape[1], observations.shape[2])
    repeated_previous = previous_actions[:, None].expand(
        -1, grid_points, -1, -1
    ).reshape(batch * grid_points, previous_actions.shape[1], 1)
    repeated_valid = valid[:, None].expand(-1, grid_points, -1).reshape(
        batch * grid_points, valid.shape[1]
    )
    candidate_actions = grid[None, :].expand(batch, -1).reshape(-1, 1)
    tracking_first, tracking_second = _critic_last_values(
        tracking_critics,
        repeated_observations,
        repeated_previous,
        repeated_valid,
        candidate_actions,
    )
    therapeutic_first, therapeutic_second = _critic_last_values(
        therapeutic_critics,
        repeated_observations,
        repeated_previous,
        repeated_valid,
        candidate_actions,
    )
    tracking = torch.maximum(tracking_first, tracking_second).reshape(
        batch, grid_points
    )
    therapeutic = torch.minimum(therapeutic_first, therapeutic_second).reshape(
        batch, grid_points
    )
    feasible_grid = tracking <= 0.0
    any_feasible = torch.any(feasible_grid, dim=1)
    masked_therapeutic = torch.where(
        feasible_grid,
        therapeutic,
        torch.full_like(therapeutic, -torch.inf),
    )
    indices = torch.argmax(masked_therapeutic, dim=1)
    rows = torch.arange(batch, device=observations.device)
    return TaskFirstCandidateSearchResult(
        actions=grid[indices, None],
        tracking_values=tracking[rows, indices],
        therapeutic_values=therapeutic[rows, indices],
        feasible=any_feasible,
        grid_indices=indices,
    )


@dataclass(frozen=True)
class ContinuousPolicyDecision:
    selected_normalized_target: float
    actor_normalized_target: float
    recovery_normalized_target: float
    selected_residual_target: float
    actor_residual_target: float
    recovery_residual_target: float
    actor_tracking_first: float
    actor_tracking_second: float
    recovery_tracking_value: float
    actor_proposal_feasible: bool
    recovery_refined: bool
    selection_branch: str
    mode: str


@dataclass(frozen=True)
class ContinuousTaskFirstSACUpdate:
    tracking_critic_loss: float
    therapeutic_critic_loss: float
    actor_loss: float
    alpha_loss: float
    alpha: float
    entropy: float
    actor_update_applied: bool
    alpha_update_applied: bool
    current_feasible_actor_fraction: float
    target_actor_path_fraction: float
    tracking_prediction_mean: float
    tracking_target_mean: float
    tracking_td_absolute_mean: float
    therapeutic_prediction_mean: float
    therapeutic_target_mean: float
    therapeutic_td_absolute_mean: float
    tracking_twin_gap_mean: float
    therapeutic_twin_gap_mean: float
    all_finite: bool


class ContinuousTaskFirstSAC:
    """Recurrent continuous SAC with explicit measured task-first routing."""

    def __init__(
        self,
        observation_dim: int,
        *,
        action_contract: ActionContract,
        seed: int,
        gamma: float = 0.95,
        learning_rate: float = 3e-4,
        tau: float = 0.005,
        initial_alpha: float = 0.2,
        target_entropy: float = -1.0,
        hidden_dim: int = 48,
    ) -> None:
        if action_contract.dimension != 1:
            raise ValueError("continuous AAN learner requires one action dimension")
        torch.manual_seed(seed)
        self.observation_dim = int(observation_dim)
        self.action_contract = action_contract
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.target_entropy = float(target_entropy)
        self.networks = ContinuousTaskFirstNetworks(
            observation_dim, hidden_dim=hidden_dim, head_dim=hidden_dim
        )
        self.actor = self.networks.actor
        self.tracking_critics = self.networks.tracking_critics
        self.therapeutic_critics = self.networks.therapeutic_critics
        self.target_tracking_critics = copy.deepcopy(self.tracking_critics)
        self.target_therapeutic_critics = copy.deepcopy(self.therapeutic_critics)
        for module in (self.target_tracking_critics, self.target_therapeutic_critics):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.log_alpha = nn.Parameter(
            torch.tensor(np.log(initial_alpha), dtype=torch.float32)
        )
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
        self.update_count = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @staticmethod
    def _optimize(
        loss: torch.Tensor, optimizer: torch.optim.Optimizer, module: nn.Module
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(module.parameters(), 10.0)
        optimizer.step()

    def _actor_action(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        valid: torch.Tensor,
        *,
        deterministic: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        observations, previous_actions = _masked_histories(
            observations, previous_actions, valid
        )
        if deterministic:
            actions, _ = self.actor.deterministic(observations, previous_actions)
            log_probability = torch.zeros(
                (*actions.shape[:2], 1),
                dtype=actions.dtype,
                device=actions.device,
            )
        else:
            actions, log_probability, _ = self.actor.sample(
                observations, previous_actions
            )
        return actions[:, -1], log_probability[:, -1, 0]

    def _decide_from_tensors(
        self,
        obs: torch.Tensor,
        previous: torch.Tensor,
        mask: torch.Tensor,
        *,
        mode: TaskMode,
        current_applied_residual: float,
        deterministic: bool,
    ) -> ContinuousPolicyDecision:
        with torch.no_grad():
            actor_action, _ = self._actor_action(
                obs, previous, mask, deterministic=deterministic
            )
            recovery = continuous_recovery_search(
                self.tracking_critics, obs, previous, mask
            )
            actor_first, actor_second = _critic_last_values(
                self.tracking_critics, obs, previous, mask, actor_action
            )
        actor_normalized = float(actor_action.item())
        recovery_normalized = float(recovery.actions.item())
        actor_residual = float(
            self.action_contract.normalized_to_residual([actor_normalized])[0]
        )
        recovery_residual = float(
            self.action_contract.normalized_to_residual([recovery_normalized])[0]
        )
        routed = select_continuous_task_first_target(
            mode=mode,
            actor_target_residual=actor_residual,
            recovery_target_residual=recovery_residual,
            current_applied_residual=float(current_applied_residual),
            actor_tracking_first=float(actor_first.item()),
            actor_tracking_second=float(actor_second.item()),
            residual_bounds=tuple(self.action_contract.bounds["delta_k"]),
        )
        selected_residual = routed.selected_target_residual
        branch = routed.selection_branch
        selected_normalized = float(
            self.action_contract.residual_to_normalized([selected_residual])[0]
        )
        return ContinuousPolicyDecision(
            selected_normalized_target=selected_normalized,
            actor_normalized_target=actor_normalized,
            recovery_normalized_target=recovery_normalized,
            selected_residual_target=selected_residual,
            actor_residual_target=actor_residual,
            recovery_residual_target=recovery_residual,
            actor_tracking_first=float(actor_first.item()),
            actor_tracking_second=float(actor_second.item()),
            recovery_tracking_value=float(recovery.conservative_values.item()),
            actor_proposal_feasible=routed.actor_proposal_feasible,
            recovery_refined=bool(recovery.refined.item()),
            selection_branch=branch,
            mode=mode.value,
        )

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
        obs = torch.as_tensor(observations, dtype=torch.float32).unsqueeze(0)
        previous = torch.as_tensor(previous_actions, dtype=torch.float32).unsqueeze(0)
        mask = torch.as_tensor(valid, dtype=torch.float32).unsqueeze(0)
        return self._decide_from_tensors(
            obs,
            previous,
            mask,
            mode=mode,
            current_applied_residual=float(current_applied_residual),
            deterministic=deterministic,
        )

    def _target_next_path(
        self, data: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        next_actor, next_log_probability = self._actor_action(
            data["next_observations"],
            data["next_previous_actions"],
            data["next_valid"],
            deterministic=False,
        )
        recovery = continuous_recovery_search(
            self.target_tracking_critics,
            data["next_observations"],
            data["next_previous_actions"],
            data["next_valid"],
        ).actions
        first, second = _critic_last_values(
            self.target_tracking_critics,
            data["next_observations"],
            data["next_previous_actions"],
            data["next_valid"],
            next_actor,
        )
        actor_feasible = torch.maximum(first, second) <= 0.0
        recovery_mode = data["next_modes"] == MODE_TO_INDEX[TaskMode.RECOVERY]
        confirm_mode = data["next_modes"] == MODE_TO_INDEX[TaskMode.CONFIRM]
        therapy_mode = data["next_modes"] == MODE_TO_INDEX[TaskMode.THERAPY]
        actor_path = therapy_mode & actor_feasible
        selected = torch.where(
            recovery_mode[:, None],
            recovery,
            torch.where(
                confirm_mode[:, None],
                data["next_applied_actions"],
                torch.where(actor_path[:, None], next_actor, recovery),
            ),
        )
        entropy_log_probability = torch.where(
            actor_path, next_log_probability, torch.zeros_like(next_log_probability)
        )
        return selected, entropy_log_probability, actor_path

    def update(
        self, batch: ContinuousTaskFirstBatch
    ) -> ContinuousTaskFirstSACUpdate:
        data = batch.tensors()
        tracking_first, tracking_second = _critic_last_values(
            self.tracking_critics,
            data["observations"],
            data["previous_actions"],
            data["valid"],
            data["actions"],
        )
        tracking_target = data["tracking_signed_margins"]
        tracking_loss = 0.5 * (
            F.smooth_l1_loss(tracking_first, tracking_target)
            + F.smooth_l1_loss(tracking_second, tracking_target)
        )
        tracking_prediction = torch.maximum(tracking_first, tracking_second)
        self._optimize(
            tracking_loss, self.tracking_optimizer, self.tracking_critics
        )

        with torch.no_grad():
            next_action, next_log_probability, target_actor_path = (
                self._target_next_path(data)
            )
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
        therapeutic_prediction = torch.minimum(
            therapeutic_first, therapeutic_second
        )
        self._optimize(
            therapeutic_loss,
            self.therapeutic_optimizer,
            self.therapeutic_critics,
        )

        actor_action, actor_log_probability = self._actor_action(
            data["observations"],
            data["previous_actions"],
            data["valid"],
            deterministic=False,
        )
        with torch.no_grad():
            actor_tracking_first, actor_tracking_second = _critic_last_values(
                self.tracking_critics,
                data["observations"],
                data["previous_actions"],
                data["valid"],
                actor_action,
            )
            actor_feasible = (
                torch.maximum(actor_tracking_first, actor_tracking_second) <= 0.0
            )
            therapy_mode = data["modes"] == MODE_TO_INDEX[TaskMode.THERAPY]
            actor_mask = therapy_mode & actor_feasible
        for parameter in self.therapeutic_critics.parameters():
            parameter.requires_grad_(False)
        actor_q_first, actor_q_second = _critic_last_values(
            self.therapeutic_critics,
            data["observations"],
            data["previous_actions"],
            data["valid"],
            actor_action,
        )
        actor_terms = self.alpha.detach() * actor_log_probability - torch.minimum(
            actor_q_first, actor_q_second
        )
        actor_update_applied = bool(torch.any(actor_mask))
        if actor_update_applied:
            actor_loss = torch.mean(actor_terms[actor_mask])
            self._optimize(actor_loss, self.actor_optimizer, self.actor)
        else:
            actor_loss = actor_terms.sum() * 0.0
        for parameter in self.therapeutic_critics.parameters():
            parameter.requires_grad_(True)

        alpha_update_applied = actor_update_applied
        if alpha_update_applied:
            alpha_loss = -torch.mean(
                self.log_alpha
                * (actor_log_probability[actor_mask].detach() + self.target_entropy)
            )
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            reported_entropy = -torch.mean(actor_log_probability[actor_mask].detach())
        else:
            alpha_loss = self.log_alpha * 0.0
            reported_entropy = actor_log_probability.sum().detach() * 0.0

        with torch.no_grad():
            for source_module, target_module in (
                (self.tracking_critics, self.target_tracking_critics),
                (self.therapeutic_critics, self.target_therapeutic_critics),
            ):
                for source, target in zip(
                    source_module.parameters(), target_module.parameters(), strict=True
                ):
                    target.mul_(1.0 - self.tau).add_(source, alpha=self.tau)
        self.update_count += 1

        values = (
            tracking_loss,
            therapeutic_loss,
            actor_loss,
            alpha_loss,
            self.alpha,
            reported_entropy,
            tracking_prediction,
            therapeutic_prediction,
            tracking_target,
            therapeutic_target,
        )
        modules = (self.actor, self.tracking_critics, self.therapeutic_critics)
        all_finite = all(bool(torch.isfinite(value).all()) for value in values)
        all_finite &= all(
            bool(torch.isfinite(parameter).all())
            for module in modules
            for parameter in module.parameters()
        )
        return ContinuousTaskFirstSACUpdate(
            tracking_critic_loss=float(tracking_loss.detach()),
            therapeutic_critic_loss=float(therapeutic_loss.detach()),
            actor_loss=float(actor_loss.detach()),
            alpha_loss=float(alpha_loss.detach()),
            alpha=float(self.alpha.detach()),
            entropy=float(reported_entropy.detach()),
            actor_update_applied=actor_update_applied,
            alpha_update_applied=alpha_update_applied,
            current_feasible_actor_fraction=float(actor_mask.float().mean()),
            target_actor_path_fraction=float(target_actor_path.float().mean()),
            tracking_prediction_mean=float(tracking_prediction.detach().mean()),
            tracking_target_mean=float(tracking_target.detach().mean()),
            tracking_td_absolute_mean=float(
                torch.mean(torch.abs(tracking_prediction.detach() - tracking_target))
            ),
            therapeutic_prediction_mean=float(
                therapeutic_prediction.detach().mean()
            ),
            therapeutic_target_mean=float(therapeutic_target.detach().mean()),
            therapeutic_td_absolute_mean=float(
                torch.mean(
                    torch.abs(therapeutic_prediction.detach() - therapeutic_target)
                )
            ),
            tracking_twin_gap_mean=float(
                torch.mean(torch.abs(tracking_first.detach() - tracking_second.detach()))
            ),
            therapeutic_twin_gap_mean=float(
                torch.mean(
                    torch.abs(
                        therapeutic_first.detach() - therapeutic_second.detach()
                    )
                )
            ),
            all_finite=bool(all_finite),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "tracking_critics": self.tracking_critics.state_dict(),
            "therapeutic_critics": self.therapeutic_critics.state_dict(),
            "target_tracking_critics": self.target_tracking_critics.state_dict(),
            "target_therapeutic_critics": self.target_therapeutic_critics.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "tracking_optimizer": self.tracking_optimizer.state_dict(),
            "therapeutic_optimizer": self.therapeutic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "update_count": self.update_count,
            "gamma": self.gamma,
            "tau": self.tau,
            "target_entropy": self.target_entropy,
        }
