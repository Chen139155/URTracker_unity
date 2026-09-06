from __future__ import annotations

import numpy as np
import pytest
import torch
from pathlib import Path
import sys

from v10_bridge.action_contract import ActionContract
from v10_candidates.continuous_task_first import TaskMode
from v10_candidates.continuous_task_first_sac import (
    ContinuousTaskFirstBatch,
    ContinuousTaskFirstSAC,
)
from v10_candidates.device_continuous_task_first_sac import (
    DeviceContinuousTaskFirstSAC,
    resolve_torch_device,
)
from v10_policy.synchronous_episode_collection import (
    CollectedTransition,
    EpisodeWorkItem,
    merge_transitions_in_declared_order,
    partition_complete_episodes,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import collect_v10_final_a_parallel_epoch as parallel_epoch
import preflight_v10_training_acceleration as acceleration_preflight


def _batch(observation_dim: int = 3) -> ContinuousTaskFirstBatch:
    rng = np.random.default_rng(7)
    batch = 4
    history = 8
    observations = rng.normal(size=(batch, history, observation_dim)).astype(np.float32)
    next_observations = rng.normal(size=(batch, history, observation_dim)).astype(np.float32)
    actions = rng.uniform(-0.5, 0.5, size=(batch, 1)).astype(np.float32)
    modes = np.full(batch, 2, dtype=np.int64)
    return ContinuousTaskFirstBatch(
        observations=observations,
        previous_actions=np.zeros((batch, history, 1), dtype=np.float32),
        valid=np.ones((batch, history), dtype=np.float32),
        actions=actions,
        current_applied_actions=np.zeros((batch, 1), dtype=np.float32),
        next_observations=next_observations,
        next_previous_actions=np.zeros((batch, history, 1), dtype=np.float32),
        next_valid=np.ones((batch, history), dtype=np.float32),
        next_applied_actions=actions.copy(),
        tracking_signed_margins=np.full(batch, -0.2, dtype=np.float32),
        therapeutic_rewards=np.full(batch, 0.1, dtype=np.float32),
        modes=modes,
        next_modes=modes.copy(),
        terminated=np.zeros(batch, dtype=np.float32),
        cell_keys=tuple(f"cell-{index}" for index in range(batch)),
    )


def _learner(cls, *, device: str | None = None):
    kwargs = {
        "action_contract": ActionContract("k_coupled_d_fixed_m_dk_m080_p120"),
        "seed": 19,
        "hidden_dim": 48,
    }
    if device is not None:
        kwargs["device"] = device
    return cls(3, **kwargs)


def test_device_resolution_is_explicit() -> None:
    assert resolve_torch_device("cpu") == torch.device("cpu")
    assert resolve_torch_device("auto").type in {"cpu", "cuda"}
    with pytest.raises(ValueError):
        resolve_torch_device("gpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_torch_device("cuda")


def test_cpu_device_wrapper_matches_reference_deterministic_decision() -> None:
    torch.set_num_threads(1)
    reference = _learner(ContinuousTaskFirstSAC)
    candidate = _learner(DeviceContinuousTaskFirstSAC, device="cpu")
    candidate.load_training_state(reference.state_dict())
    observations = np.arange(8 * 3, dtype=np.float32).reshape(8, 3) / 100.0
    previous = np.zeros((8, 1), dtype=np.float32)
    valid = np.ones(8, dtype=np.float32)
    expected = reference.decide(
        observations,
        previous,
        valid,
        mode=TaskMode.THERAPY,
        current_applied_residual=0.0,
        deterministic=True,
    )
    actual = candidate.decide(
        observations,
        previous,
        valid,
        mode=TaskMode.THERAPY,
        current_applied_residual=0.0,
        deterministic=True,
    )
    assert actual.selection_branch == expected.selection_branch
    assert actual.selected_normalized_target == pytest.approx(
        expected.selected_normalized_target, abs=1e-7
    )


def test_cpu_device_wrapper_updates_and_restores_optimizer_state() -> None:
    torch.set_num_threads(1)
    learner = _learner(DeviceContinuousTaskFirstSAC, device="cpu")
    first = learner.update(_batch())
    assert first.all_finite
    restored = _learner(DeviceContinuousTaskFirstSAC, device="cpu")
    restored.load_training_state(learner.state_dict())
    assert restored.update_count == 1
    second = restored.update(_batch())
    assert second.all_finite
    assert restored.update_count == 2


def test_parallel_merge_restores_declared_episode_and_decision_order() -> None:
    items = tuple(
        EpisodeWorkItem(index, f"level-{index}", index + 1, index + 101)
        for index in range(7)
    )
    groups = partition_complete_episodes(items, 3)
    results = [
        tuple(
            CollectedTransition(
                item.global_episode_index,
                decision,
                item.level_key,
                {"value": (item.global_episode_index, decision)},
            )
            for item in group
            for decision in range(2)
        )
        for group in reversed(groups)
    ]
    merged = merge_transitions_in_declared_order(
        items, results, decisions_per_episode=2
    )
    assert [row.payload["value"] for row in merged] == [
        (episode, decision) for episode in range(7) for decision in range(2)
    ]


def test_parallel_merge_rejects_missing_transition() -> None:
    items = (EpisodeWorkItem(0, "level-0", 1, 2),)
    with pytest.raises(ValueError, match="coverage mismatch"):
        merge_transitions_in_declared_order(items, [[]], decisions_per_episode=2)


def test_final_a_epoch_plan_has_stable_unique_seeds_and_complete_groups(tmp_path) -> None:
    items = parallel_epoch.build_epoch_work_items(2, tmp_path)
    assert len(items) == 72
    assert len({item.global_episode_index for item in items}) == 72
    assert len({item.environment_seed for item in items}) == 72
    assert len({item.policy_seed for item in items}) == 72
    assert all(item.payload.exploration_targets is None for item in items)
    groups = partition_complete_episodes(items, 4)
    assert [len(group) for group in groups] == [18, 18, 18, 18]


def test_first_epoch_plan_retains_registered_exploration(tmp_path) -> None:
    items = parallel_epoch.build_epoch_work_items(0, tmp_path)
    assert all(len(item.payload.exploration_targets) == 50 for item in items)
    assert all(
        np.max(np.abs(item.payload.exploration_targets)) <= 1.0 for item in items
    )


def test_static_preflight_declares_reproducibility_manifest_fields() -> None:
    result = acceleration_preflight.preflight("cpu", 4)
    fields = set(result["required_formal_manifest_fields"])
    assert {
        "device_resolved",
        "worker_count",
        "ordered_episode_plan_sha256",
        "per_episode_environment_seeds",
        "per_episode_policy_seeds",
    } <= fields
    assert result["all_passed"]


def test_parallel_entry_refuses_implicit_formal_collection(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["collect_v10_final_a_parallel_epoch.py"])
    with pytest.raises(RuntimeError, match="formal collection is not authorized"):
        parallel_epoch.main()
