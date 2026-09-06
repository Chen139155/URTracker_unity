"""Replay stores for the isolated 10 Hz A/B training conditions."""

from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

from v10_candidates.continuous_task_first_sac import (
    ContinuousTaskFirstBatch,
    EqualCellContinuousReplay,
)


GAZE_ROLES = ("gaze_actionable", "gaze_consequence", "ordinary_closed_loop")


class Outer10HzLevelReplay(EqualCellContinuousReplay):
    """Equal-level replay with optional within-level gaze-role rotation."""

    def __init__(
        self,
        observation_dim: int,
        level_keys: Sequence[str],
        *,
        condition: str,
        history_steps: int = 40,
        capacity: int = 262_144,
        seed: int,
    ) -> None:
        condition_value = str(condition).upper()
        if condition_value not in {"A", "B"}:
            raise ValueError("condition must be A or B")
        super().__init__(
            observation_dim,
            history_steps,
            level_keys,
            capacity=capacity,
            seed=seed,
        )
        self.condition = condition_value
        self.active_level: str | None = None
        self.replay_roles = np.full(capacity, "ordinary_closed_loop", dtype=object)
        self._sample_cycles: dict[tuple[str, str], list[int]] = {}
        self._role_offsets = {key: 0 for key in self.declared_cells}

    def add(self, *, replay_role: str = "ordinary_closed_loop", **kwargs: Any) -> None:
        if self.active_level is not None:
            kwargs["cell_key"] = self.active_level
        role = str(replay_role)
        if role not in GAZE_ROLES:
            raise ValueError("unknown replay role")
        index = self._cursor
        super().add(**kwargs)
        self.replay_roles[index] = role if self.condition == "A" else "ordinary_closed_loop"

    def reset_sample_cycles(self) -> None:
        self._sample_cycles.clear()

    def _eligible_cycle(self, level: str, role: str) -> list[int]:
        key = (level, role)
        cycle = self._sample_cycles.setdefault(key, [])
        if not cycle:
            mask = self.cell_keys[: self._size] == level
            if self.condition == "A":
                mask &= self.replay_roles[: self._size] == role
            eligible = np.flatnonzero(mask)
            if not len(eligible) and role != "ordinary_closed_loop":
                return self._eligible_cycle(level, "ordinary_closed_loop")
            if not len(eligible):
                raise ValueError(f"replay level has no transitions: {level}")
            cycle.extend(
                int(value) for value in eligible[self._rng.permutation(len(eligible))]
            )
        return cycle

    def _next_index(self, level: str) -> int:
        role = "ordinary_closed_loop"
        if self.condition == "A":
            offset = self._role_offsets[level]
            role = GAZE_ROLES[offset % len(GAZE_ROLES)]
            self._role_offsets[level] = offset + 1
        return self._eligible_cycle(level, role).pop()

    def sample_equal(self, per_cell: int = 1) -> ContinuousTaskFirstBatch:
        if per_cell != 1:
            raise ValueError("10 Hz replay draws exactly one transition per level")
        chosen = np.asarray(
            [self._next_index(level) for level in self.declared_cells], dtype=np.int64
        )
        order = self._rng.permutation(len(chosen))
        indices = chosen[order]
        keys = tuple(self.declared_cells[int(value)] for value in order)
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
            cell_keys=keys,
        )

    def counts_by_role(self) -> dict[str, int]:
        return {
            role: int(np.sum(self.replay_roles[: self._size] == role))
            for role in GAZE_ROLES
        }

    def serializable_state(self) -> dict[str, Any]:
        names = (
            "observations", "previous_actions", "valid", "actions",
            "current_applied_actions", "next_observations",
            "next_previous_actions", "next_valid", "next_applied_actions",
            "tracking_signed_margins", "therapeutic_rewards", "modes",
            "next_modes", "terminated", "cell_keys", "replay_roles",
        )
        return {
            "condition": self.condition,
            "cursor": self._cursor,
            "size": self._size,
            "rng_state": self._rng.bit_generator.state,
            "sample_cycles": copy.deepcopy(self._sample_cycles),
            "role_offsets": dict(self._role_offsets),
            "arrays": {name: getattr(self, name)[: self._size].copy() for name in names},
        }

    def load_serializable_state(self, state: dict[str, Any]) -> None:
        if str(state["condition"]) != self.condition:
            raise ValueError("replay condition mismatch")
        self._cursor = int(state["cursor"])
        self._size = int(state["size"])
        self._rng.bit_generator.state = state["rng_state"]
        self._sample_cycles = copy.deepcopy(state["sample_cycles"])
        self._role_offsets = {str(k): int(v) for k, v in state["role_offsets"].items()}
        for name, values in state["arrays"].items():
            getattr(self, name)[: self._size] = values
