"""Synchronous complete-episode collection for the isolated 10 Hz path."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.action_conditioned_training import ActionConditionedScenario  # noqa: E402
from v10_candidates.device_continuous_task_first_sac import (  # noqa: E402
    DeviceContinuousTaskFirstSAC,
)
from v10_policy.synchronous_episode_collection import (  # noqa: E402
    CollectedTransition,
    EpisodeWorkItem,
    merge_indexed_transitions_in_declared_order,
    partition_complete_episodes,
)


@dataclass(frozen=True)
class EpisodePayload:
    scenario: ActionConditionedScenario
    shard: str
    split: str
    exploration_targets: tuple[float, ...] | None
    deterministic: bool = False


@dataclass(frozen=True)
class CompleteEpisodeResult:
    global_episode_index: int
    level_key: str
    compact_episode: dict[str, Any]
    transitions: tuple[CollectedTransition, ...]
    shard: str


class _TransitionCollector:
    def __init__(self, level_key: str) -> None:
        self.level_key = level_key
        self.rows: list[dict[str, Any]] = []

    def add(self, **kwargs: Any) -> None:
        value = dict(kwargs)
        value["cell_key"] = self.level_key
        self.rows.append(value)


def _cpu_module_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def frozen_worker_inference_state(learner: Any) -> dict[str, Any]:
    return {
        "actor": _cpu_module_state(learner.actor),
        "tracking_critics": _cpu_module_state(learner.tracking_critics),
        "therapeutic_critics": _cpu_module_state(learner.therapeutic_critics),
    }


def build_work_items(
    *,
    scenarios: Sequence[ActionConditionedScenario],
    global_episode_start: int,
    shard_root: Path,
    split: str,
    exploration: bool,
    deterministic: bool = False,
) -> tuple[EpisodeWorkItem, ...]:
    items = []
    for local_index, scenario in enumerate(scenarios):
        global_episode = global_episode_start + local_index
        environment_seed = legacy72._seed(
            legacy72.SCHEDULER_SEED, global_episode, 10
        )
        policy_seed = legacy72._seed(legacy72.TRAIN_SEED, global_episode, 10)
        targets = (
            tuple(float(value) for value in common.persistent_exploration_targets(global_episode))
            if exploration
            else None
        )
        items.append(
            EpisodeWorkItem(
                global_episode_index=global_episode,
                level_key=legacy72.level_key(scenario),
                environment_seed=environment_seed,
                policy_seed=policy_seed,
                payload=EpisodePayload(
                    scenario=scenario,
                    shard=str((shard_root / f"episode_{global_episode:04d}").resolve()),
                    split=split,
                    exploration_targets=targets,
                    deterministic=bool(deterministic),
                ),
            )
        )
    return tuple(items)


def _collect_worker_group(
    config: Any,
    inference_state: dict[str, Any],
    items: Sequence[EpisodeWorkItem],
    allowed_gaze_trials: frozenset[int],
    torch_threads: int,
) -> tuple[CompleteEpisodeResult, ...]:
    torch.set_num_threads(torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    probe = common.single_scenario_env(
        config,
        items[0].payload.scenario,
        scheduler_seed=items[0].environment_seed,
        allowed_gaze_trials=allowed_gaze_trials,
        record=False,
    )
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    learner = DeviceContinuousTaskFirstSAC(
        observation_dim,
        action_contract=ActionContract(
            config.action_profile,
            parameter_mapping=config.impedance_parameter_mapping,
        ),
        seed=legacy72.TRAIN_SEED,
        gamma=common.TIMING.learner_gamma,
        hidden_dim=48,
        device="cpu",
    )
    learner.load_inference_state(inference_state)
    results = []
    for item in items:
        payload = item.payload
        torch.manual_seed(item.policy_seed)
        np.random.seed(item.policy_seed % (2**32))
        shard = Path(payload.shard)
        shard.mkdir(parents=True, exist_ok=False)
        recorder = mechanism.RunRecorder(root=shard)
        replay = _TransitionCollector(item.level_key)
        env = common.single_scenario_env(
            config,
            payload.scenario,
            scheduler_seed=item.environment_seed,
            allowed_gaze_trials=allowed_gaze_trials,
            record=True,
        )
        try:
            episode = common.run_episode(
                env=env,
                config=config,
                learner=learner,
                replay=replay,
                recorder=recorder,
                episode_index=item.global_episode_index,
                split=payload.split,
                exploration_targets=(
                    None
                    if payload.exploration_targets is None
                    else np.asarray(payload.exploration_targets, dtype=np.float64)
                ),
                deterministic=payload.deterministic,
                reset_seed=item.environment_seed,
            )
        finally:
            env.close()
            recorder.close()
        if len(replay.rows) != common.TIMING.replay_decisions:
            raise RuntimeError("episode returned the wrong replay-transition count")
        transitions = tuple(
            CollectedTransition(
                item.global_episode_index,
                decision_index,
                item.level_key,
                row,
            )
            for decision_index, row in enumerate(replay.rows)
        )
        results.append(
            CompleteEpisodeResult(
                item.global_episode_index,
                item.level_key,
                mechanism._compact_episode(episode),
                transitions,
                str(shard.resolve()),
            )
        )
    return tuple(results)


def collect_parallel(
    *,
    config: Any,
    learner: Any,
    replay: Any,
    items: Sequence[EpisodeWorkItem],
    allowed_gaze_trials: frozenset[int],
    worker_count: int,
    torch_threads_per_worker: int = 1,
) -> dict[str, Any]:
    groups = partition_complete_episodes(items, worker_count)
    inference_state = frozen_worker_inference_state(learner)
    completed: list[CompleteEpisodeResult] = []
    with ProcessPoolExecutor(max_workers=len(groups)) as executor:
        futures = [
            executor.submit(
                _collect_worker_group,
                config,
                inference_state,
                group,
                allowed_gaze_trials,
                torch_threads_per_worker,
            )
            for group in groups
        ]
        for future in as_completed(futures):
            completed.extend(future.result())
    merged = merge_indexed_transitions_in_declared_order(
        items,
        [result.transitions for result in completed],
        replay_decision_indices=common.TIMING.replay_decision_indices,
    )
    for transition in merged:
        replay.active_level = transition.level_key
        replay.add(**transition.payload)
    order = {item.global_episode_index: offset for offset, item in enumerate(items)}
    episodes = sorted(completed, key=lambda result: order[result.global_episode_index])
    return {
        "episode_count": len(episodes),
        "logged_decision_count": len(episodes) * common.TIMING.episode_decisions,
        "replay_transition_count": len(merged),
        "physical_sample_count": sum(
            int(result.compact_episode["physical_step_count"]) for result in episodes
        ),
        "worker_count": len(groups),
        "ordered_episode_indices": [result.global_episode_index for result in episodes],
        "episode_shards": [result.shard for result in episodes],
        "episodes": [result.compact_episode for result in episodes],
    }
