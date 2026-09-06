from types import MethodType
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_k30_qualified_only_actor_loss_path_v10 import _actor_step
from v10_candidates.discrete_recurrent_sac import OrderedHistory
from v10_candidates.task_first_discrete_sac import TaskFirstDiscreteSAC


def _batch(batch_size: int = 8):
    histories = []
    for index in range(batch_size):
        history = OrderedHistory(3, 8, 4)
        history.append(
            np.asarray([index / batch_size, 0.1, -0.2], dtype=np.float32),
            None,
        )
        histories.append(history.snapshot())
    return tuple(
        torch.as_tensor(np.stack([row[item] for row in histories]), dtype=dtype)
        for item, dtype in enumerate(
            (torch.float32, torch.long, torch.float32)
        )
    )


def test_qualified_only_audit_skips_recovery_only_actor_update() -> None:
    frozen = TaskFirstDiscreteSAC(
        3,
        8,
        seed=31,
        gamma=0.95,
        secondary_objective="maximum_therapeutic_return",
    )

    def no_feasible_values(self, observations, previous_actions, valid, *, targets):
        tracking = torch.ones((len(observations), 8), dtype=torch.float32)
        return tracking, torch.zeros_like(tracking)

    frozen._policy_values = MethodType(no_feasible_values, frozen)
    legacy_actor = frozen._target_copy(frozen.actor)
    qualified_actor = frozen._target_copy(frozen.actor)
    for parameter in legacy_actor.parameters():
        parameter.requires_grad_(True)
    for parameter in qualified_actor.parameters():
        parameter.requires_grad_(True)
    legacy_before = [value.detach().clone() for value in legacy_actor.parameters()]
    qualified_before = [
        value.detach().clone() for value in qualified_actor.parameters()
    ]
    legacy = _actor_step(
        actor=legacy_actor,
        optimizer=torch.optim.Adam(legacy_actor.parameters(), lr=3e-4),
        frozen=frozen,
        tensors=_batch(),
        mode="legacy_recovery_cross_entropy",
    )
    qualified = _actor_step(
        actor=qualified_actor,
        optimizer=torch.optim.Adam(qualified_actor.parameters(), lr=3e-4),
        frozen=frozen,
        tensors=_batch(),
        mode="qualified_only",
    )
    assert legacy["update_applied"]
    assert not qualified["update_applied"]
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            legacy_before, legacy_actor.parameters(), strict=True
        )
    )
    assert all(
        torch.equal(before, after)
        for before, after in zip(
            qualified_before, qualified_actor.parameters(), strict=True
        )
    )


def test_both_audit_paths_update_when_tracking_has_qualified_actions() -> None:
    frozen = TaskFirstDiscreteSAC(
        3,
        8,
        seed=32,
        gamma=0.95,
        secondary_objective="maximum_therapeutic_return",
    )

    def feasible_values(self, observations, previous_actions, valid, *, targets):
        tracking = -torch.ones((len(observations), 8), dtype=torch.float32)
        therapeutic = torch.linspace(-0.2, 0.3, 8).repeat(len(observations), 1)
        return tracking, therapeutic

    frozen._policy_values = MethodType(feasible_values, frozen)
    for mode in ("legacy_recovery_cross_entropy", "qualified_only"):
        actor = frozen._target_copy(frozen.actor)
        for parameter in actor.parameters():
            parameter.requires_grad_(True)
        result = _actor_step(
            actor=actor,
            optimizer=torch.optim.Adam(actor.parameters(), lr=3e-4),
            frozen=frozen,
            tensors=_batch(),
            mode=mode,
        )
        assert result["update_applied"]
        assert result["qualified_fraction"] == 1.0
        assert result["finite"]
