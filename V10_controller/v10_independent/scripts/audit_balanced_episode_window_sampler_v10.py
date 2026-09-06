"""Run the full-budget zero-simulation balanced replay audit."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.balanced_recurrent_replay import (  # noqa: E402
    BalancedEpisodeSequenceReplay,
)


CONTRACT = ROOT / "docs" / "V10_BALANCED_COMPLETE_EPISODE_RECURRENT_SAC_DESIGN.md"
REPORT = ROOT / "reports" / "E1_BALANCED_EPISODE_WINDOW_SAMPLER_AUDIT.json"
EPISODES = 72
UPDATES = 3250
BATCH_SIZE = 32
OBSERVATION_DIM = 13
ACTION_DIM = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dummy_episode(index: int) -> dict[str, np.ndarray]:
    steps = 50
    observations = np.full(
        (steps + 1, OBSERVATION_DIM), float(index), dtype=np.float32
    )
    actions = np.zeros((steps, ACTION_DIM), dtype=np.float32)
    components = np.zeros((steps, 3), dtype=np.float64)
    terminated = np.zeros(steps, dtype=bool)
    truncated = np.zeros(steps, dtype=bool)
    truncated[-1] = True
    return {
        "observations": observations,
        "commanded_actions": actions,
        "executed_actions": actions.copy(),
        "rewards": components.sum(axis=1),
        "reward_components": components,
        "terminated": terminated,
        "truncated": truncated,
    }


def run() -> dict:
    if REPORT.exists():
        raise FileExistsError(f"sampler audit already exists: {REPORT}")
    replay = BalancedEpisodeSequenceReplay(
        OBSERVATION_DIM,
        ACTION_DIM,
        expected_episode_count=EPISODES,
        seed=2026080631,
    )
    for episode_index in range(EPISODES):
        replay.add_episode(
            session_id=f"episode-{episode_index}",
            scenario_group_id=f"group-{episode_index // 9}",
            **_dummy_episode(episode_index),
        )

    contiguous = True
    boundary_safe = True
    identity_safe = True
    for _ in range(UPDATES):
        batch = replay.sample(BATCH_SIZE)
        contiguous &= bool(np.all(np.diff(batch.decision_indices, axis=1) == 1))
        boundary_safe &= bool(
            np.all(batch.decision_indices >= 0)
            and np.all(batch.decision_indices < 50)
        )
        for batch_index, session_id in enumerate(batch.session_ids):
            expected = float(session_id.split("-")[-1])
            identity_safe &= bool(
                np.all(batch.observations[batch_index] == expected)
            )
    sampling = replay.sampling_audit()
    gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "full_declared_draw_budget": (
            sampling["total_draw_count"] == UPDATES * BATCH_SIZE
        ),
        "episode_draw_counts_differ_by_at_most_one": (
            sampling["episode_draw_count_span"] <= 1
        ),
        "start_counts_differ_by_at_most_one_within_episode": (
            sampling["maximum_within_episode_start_count_span"] <= 1
        ),
        "all_sequences_are_contiguous": contiguous,
        "no_sequence_crosses_episode_boundary": boundary_safe,
        "session_identity_never_mixes": identity_safe,
    }
    paths = (
        CONTRACT,
        ROOT / "src" / "v10_candidates" / "recurrent_sac.py",
        ROOT / "src" / "v10_candidates" / "balanced_recurrent_replay.py",
        Path(__file__),
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "zero-simulation balanced complete-episode replay audit",
        "simulation_steps": 0,
        "network_updates": 0,
        "episode_count": EPISODES,
        "update_budget": UPDATES,
        "batch_size": BATCH_SIZE,
        "sampling": sampling,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "phase0_collection_authorized": bool(all(gates.values())),
        "source_hashes": {
            str(path.resolve()): _sha256(path) for path in paths
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_gates_passed": report["all_gates_passed"],
                "total_draw_count": sampling["total_draw_count"],
                "episode_draw_count_span": sampling[
                    "episode_draw_count_span"
                ],
                "maximum_start_count_span": sampling[
                    "maximum_within_episode_start_count_span"
                ],
                "gates": gates,
            },
            indent=2,
        )
    )
    return report


def main() -> int:
    report = run()
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
