from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.device_continuous_task_first_sac import resolve_torch_device  # noqa: E402
from v10_policy.synchronous_episode_collection import (  # noqa: E402
    CollectedTransition,
    EpisodeWorkItem,
    merge_transitions_in_declared_order,
    partition_complete_episodes,
)


def preflight(device_request: str, worker_count: int) -> dict[str, object]:
    resolved = resolve_torch_device(device_request)
    items = tuple(
        EpisodeWorkItem(
            global_episode_index=index,
            level_key=f"level-{index:02d}",
            environment_seed=10_000 + index,
            policy_seed=20_000 + index,
        )
        for index in range(72)
    )
    groups = partition_complete_episodes(items, worker_count)
    results = []
    for group in reversed(groups):
        results.append(
            tuple(
                CollectedTransition(
                    global_episode_index=item.global_episode_index,
                    decision_index=decision,
                    level_key=item.level_key,
                    payload={"marker": (item.global_episode_index, decision)},
                )
                for item in group
                for decision in range(50)
            )
        )
    merged = merge_transitions_in_declared_order(
        items, results, decisions_per_episode=50
    )
    expected_markers = [
        (item.global_episode_index, decision)
        for item in items
        for decision in range(50)
    ]
    actual_markers = [tuple(row.payload["marker"]) for row in merged]
    gates = {
        "exact_seventy_two_episode_plan": len(items) == 72,
        "worker_groups_cover_plan_once": sum(len(group) for group in groups) == 72,
        "exact_three_thousand_six_hundred_transitions": len(merged) == 3_600,
        "merge_ignores_worker_completion_order": actual_markers == expected_markers,
        "explicit_worker_count_respected": len(groups) == min(worker_count, 72),
    }
    return {
        "project": "V10",
        "scope": "training acceleration static preflight; no simulation or update",
        "device_requested": device_request,
        "device_resolved": str(resolved),
        "worker_count_requested": worker_count,
        "worker_group_sizes": [len(group) for group in groups],
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "platform": platform.platform(),
        },
        "required_formal_manifest_fields": [
            "device_requested",
            "device_resolved",
            "torch_version",
            "torch_cuda_version",
            "gpu_name",
            "worker_count",
            "torch_threads_per_worker",
            "ordered_episode_plan_sha256",
            "per_episode_environment_seeds",
            "per_episode_policy_seeds",
        ],
        "gates": gates,
        "all_passed": all(gates.values()),
        "simulation_started": False,
        "network_update": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = preflight(args.device, args.workers)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
