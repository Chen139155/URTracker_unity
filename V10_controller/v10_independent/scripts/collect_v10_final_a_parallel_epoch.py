"""Synchronous process-parallel collection for a future final-A epoch.

This module is intentionally not imported by the running final-B process. It
contains the real worker path but does not start collection when imported.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
import shutil
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as final72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.action_conditioned_training import ActionConditionedScenario  # noqa: E402
from v10_candidates.device_continuous_task_first_sac import (  # noqa: E402
    DeviceContinuousTaskFirstSAC,
)
from v10_policy.synchronous_episode_collection import (  # noqa: E402
    CollectedTransition,
    EpisodeWorkItem,
    merge_transitions_in_declared_order,
    partition_complete_episodes,
)


@dataclass(frozen=True)
class FinalAEpisodePayload:
    scenario: ActionConditionedScenario
    shard: str
    split: str
    exploration_targets: tuple[float, ...] | None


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
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def frozen_worker_inference_state(learner: Any) -> dict[str, Any]:
    """Snapshot only the actor and tracking Critics used during collection."""

    return {
        "actor": _cpu_module_state(learner.actor),
        "tracking_critics": _cpu_module_state(learner.tracking_critics),
    }


def build_epoch_work_items(epoch_index: int, shard_root: Path) -> tuple[EpisodeWorkItem, ...]:
    scenarios = final72.ordered_training_scenarios(epoch_index)
    items = []
    for local_index, scenario in enumerate(scenarios):
        global_episode = epoch_index * final72.LEVEL_COUNT + local_index
        environment_seed = final72._seed(
            final72.SCHEDULER_SEED, epoch_index, local_index
        )
        policy_seed = final72._seed(
            final72.TRAIN_SEED, epoch_index, local_index, 1
        )
        exploration = (
            tuple(float(value) for value in final72.persistent_exploration_targets(global_episode))
            if epoch_index == 0
            else None
        )
        items.append(
            EpisodeWorkItem(
                global_episode_index=global_episode,
                level_key=final72.level_key(scenario),
                environment_seed=environment_seed,
                policy_seed=policy_seed,
                payload=FinalAEpisodePayload(
                    scenario=scenario,
                    shard=str((shard_root / f"episode_{global_episode:04d}").resolve()),
                    split=f"training_epoch_{epoch_index + 1:02d}",
                    exploration_targets=exploration,
                ),
            )
        )
    return tuple(items)


def _collect_worker_group(
    config: Any,
    inference_state: dict[str, Any],
    items: Sequence[EpisodeWorkItem],
    torch_threads: int,
) -> tuple[CompleteEpisodeResult, ...]:
    if torch_threads <= 0:
        raise ValueError("torch_threads must be positive")
    torch.set_num_threads(torch_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # A spawned worker can reach this function only once; this guard keeps
        # direct unit invocation from changing an already initialized runtime.
        pass

    probe_payload = items[0].payload
    probe = final72._single_scenario_env(
        config,
        probe_payload.scenario,
        scheduler_seed=items[0].environment_seed,
        allowed_gaze_trials=final72.TRAIN_GAZE,
        record=False,
    )
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    learner = DeviceContinuousTaskFirstSAC(
        observation_dim,
        action_contract=ActionContract(config.action_profile),
        seed=final72.TRAIN_SEED,
        gamma=0.95,
        learning_rate=3e-4,
        tau=0.005,
        initial_alpha=0.2,
        target_entropy=-1.0,
        hidden_dim=48,
        device="cpu",
    )
    learner.load_inference_state(inference_state)

    results: list[CompleteEpisodeResult] = []
    for item in items:
        payload = item.payload
        torch.manual_seed(item.policy_seed)
        np.random.seed(item.policy_seed % (2**32))
        shard = Path(payload.shard)
        shard.mkdir(parents=True, exist_ok=False)
        recorder = mechanism.RunRecorder(root=shard)
        replay = _TransitionCollector(item.level_key)
        env = final72._single_scenario_env(
            config,
            payload.scenario,
            scheduler_seed=item.environment_seed,
            allowed_gaze_trials=final72.TRAIN_GAZE,
            record=True,
        )
        try:
            episode = mechanism._run_episode(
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
                deterministic=False,
                reset_seed=item.environment_seed,
            )
        finally:
            env.close()
            recorder.close()
        if len(replay.rows) != final72.DECISIONS_PER_EPISODE:
            raise RuntimeError("complete episode did not return exactly 50 transitions")
        transitions = tuple(
            CollectedTransition(
                global_episode_index=item.global_episode_index,
                decision_index=decision_index,
                level_key=item.level_key,
                payload=row,
            )
            for decision_index, row in enumerate(replay.rows)
        )
        results.append(
            CompleteEpisodeResult(
                global_episode_index=item.global_episode_index,
                level_key=item.level_key,
                compact_episode=mechanism._compact_episode(episode),
                transitions=transitions,
                shard=str(shard.resolve()),
            )
        )
    return tuple(results)


def collect_parallel_epoch(
    *,
    config: Any,
    learner: Any,
    replay: Any,
    epoch_index: int,
    shard_root: Path,
    worker_count: int,
    torch_threads_per_worker: int = 1,
) -> dict[str, Any]:
    """Collect one frozen-policy epoch and then merge into replay synchronously."""

    items = build_epoch_work_items(epoch_index, shard_root)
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
                torch_threads_per_worker,
            )
            for group in groups
        ]
        for future in as_completed(futures):
            completed.extend(future.result())

    merged = merge_transitions_in_declared_order(
        items,
        [result.transitions for result in completed],
        decisions_per_episode=final72.DECISIONS_PER_EPISODE,
    )
    for transition in merged:
        replay.active_level = transition.level_key
        replay.add(**transition.payload)
    episode_order = {item.global_episode_index: offset for offset, item in enumerate(items)}
    ordered_episodes = sorted(
        completed, key=lambda result: episode_order[result.global_episode_index]
    )
    return {
        "episode_count": len(ordered_episodes),
        "decision_count": len(merged),
        "physical_sample_count": sum(
            int(result.compact_episode["physical_step_count"])
            for result in ordered_episodes
        ),
        "worker_count": len(groups),
        "torch_threads_per_worker": torch_threads_per_worker,
        "ordered_episode_indices": [
            result.global_episode_index for result in ordered_episodes
        ],
        "episode_shards": [result.shard for result in ordered_episodes],
        "episodes": [result.compact_episode for result in ordered_episodes],
    }


def run_one_episode_process_smoke(output: Path) -> dict[str, Any]:
    """Run one frozen-A episode through an actual spawned worker process."""

    if output.exists():
        raise FileExistsError(f"smoke output already exists: {output}")
    import train_v10_final_k30_k60_fresh_ab as suite

    checkpoint_path = Path(suite.CONDITIONS["A"]["output"]) / "final_policy.checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = suite.config_for("A")
    probe = final72._single_scenario_env(
        config,
        final72.ordered_training_scenarios(1)[0],
        scheduler_seed=final72._seed(final72.SCHEDULER_SEED, 1, 0),
        allowed_gaze_trials=final72.TRAIN_GAZE,
        record=False,
    )
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    learner = DeviceContinuousTaskFirstSAC(
        observation_dim,
        action_contract=ActionContract(config.action_profile),
        seed=final72.TRAIN_SEED,
        hidden_dim=48,
        device="cpu",
    )
    learner.load_inference_state(checkpoint["learner"])
    output.mkdir(parents=True, exist_ok=False)
    items = build_epoch_work_items(1, output / "episode_shards")[:1]
    inference_state = frozen_worker_inference_state(learner)
    try:
        with ProcessPoolExecutor(max_workers=1) as executor:
            result = executor.submit(
                _collect_worker_group, config, inference_state, items, 1
            ).result()
        episode = result[0]
        gates = {
            "one_complete_episode": len(result) == 1,
            "exact_fifty_transitions": len(episode.transitions) == 50,
            "exact_1250_physical_samples": (
                int(episode.compact_episode["physical_step_count"]) == 1_250
            ),
            "complete_and_finite": bool(
                episode.compact_episode["completed_by_time_limit"]
                and episode.compact_episode["finite"]
                and not episode.compact_episode["numerical_failure"]
            ),
            "all_required_shard_files": all(
                (Path(episode.shard) / name).is_file()
                for name in (
                    "physical.jsonl.gz",
                    "decision.jsonl.gz",
                    "physical.npz",
                    "decision.npz",
                    "events.csv",
                    "episodes.csv",
                    "training.csv",
                )
            ),
        }
        report = {
            "project": "V10",
            "scope": "one-episode spawned-process acceleration smoke",
            "source_checkpoint": str(checkpoint_path.resolve()),
            "formal_training": False,
            "network_update": False,
            "worker_count": 1,
            "torch_threads_per_worker": 1,
            "episode_index": episode.global_episode_index,
            "level_key": episode.level_key,
            "decision_count": len(episode.transitions),
            "physical_sample_count": int(
                episode.compact_episode["physical_step_count"]
            ),
            "gates": gates,
            "all_passed": all(gates.values()),
        }
        (output / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return report
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--describe-only", action="store_true")
    parser.add_argument("--smoke-output", type=Path)
    args = parser.parse_args()
    if args.smoke_output is not None:
        result = run_one_episode_process_smoke(args.smoke_output.resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["all_passed"] else 2
    if not args.describe_only:
        raise RuntimeError(
            "formal collection is not authorized from this standalone entry point"
        )
    print(
        json.dumps(
            {
                "project": "V10",
                "scope": "future final-A synchronous parallel epoch collector",
                "formal_collection_started": False,
                "worker_counts_to_benchmark": [1, 2, 4, 6],
                "torch_threads_per_worker": 1,
                "epoch_barrier_preserved": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
