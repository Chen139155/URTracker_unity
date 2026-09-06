"""Train condition A's processed-gaze input columns on matched B samples."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_v10_10hz_stage1_small_ab as stage1  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_no_gaze as no_gaze  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousOrderedHistory,
    EqualCellContinuousReplay,
)
from v10_candidates.gaze_processor_task_first_sac import (  # noqa: E402
    DeviceGazeProcessorTaskFirstSAC,
)


SOURCE = ROOT / "reports" / "E8_V10_10HZ_STAGE1_SMALL_AB_20260813"
B_CHECKPOINT = SOURCE / "B" / "small_policy.checkpoint.pt"
A_SHARDS = SOURCE / "A" / "training_shards"
UPDATES = 2_880
HISTORY_STEPS = 40


class AuditedNaturalReplay(EqualCellContinuousReplay):
    """B's natural equal-level sampler with persisted transition exposure."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_indices = np.empty(0, dtype=np.int64)
        self.exposure = np.zeros(self.capacity, dtype=np.int64)

    def sample_equal(self, per_cell: int):
        if per_cell != 1:
            raise ValueError("small gaze-processor training draws one row per level")
        chosen = []
        sampled_cells = []
        for cell in self.declared_cells:
            eligible = np.flatnonzero(self.cell_keys[: self._size] == cell)
            if not len(eligible):
                raise ValueError(f"replay cell has no transitions: {cell}")
            index = int(self._rng.choice(eligible, size=1, replace=True)[0])
            chosen.append(index)
            sampled_cells.append(cell)
        order = self._rng.permutation(len(chosen))
        self.last_indices = np.asarray(chosen, dtype=np.int64)[order]
        self.exposure[self.last_indices] += 1
        indices = self.last_indices
        from v10_candidates.continuous_task_first_sac import ContinuousTaskFirstBatch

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
            cell_keys=tuple(sampled_cells[int(value)] for value in order),
        )


def _rows(episode: int) -> list[dict[str, Any]]:
    path = A_SHARDS / f"episode_{episode:04d}" / "decision.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != common.TIMING.episode_decisions:
        raise RuntimeError(f"episode {episode} has the wrong decision count")
    return rows


def _reconstruct() -> tuple[AuditedNaturalReplay, dict[str, Any]]:
    scenarios = stage1.small_scenarios()
    levels = tuple(legacy72.level_key(scenario) for scenario in scenarios)
    replay = AuditedNaturalReplay(
        13,
        HISTORY_STEPS,
        levels,
        capacity=8_192,
        seed=legacy72.TRAIN_SEED,
    )
    role_counts: Counter[str] = Counter()
    mechanical_match = True
    for episode, level in enumerate(levels):
        rows = _rows(episode)
        history = ContinuousOrderedHistory(13, HISTORY_STEPS)
        history.append(np.asarray(rows[0]["start_observation"], dtype=np.float32), None)
        previous_applied = 0.0
        for index, row in enumerate(rows):
            state = history.snapshot()
            start = np.asarray(row["start_observation"], dtype=np.float32)
            if not np.array_equal(state[0][-1], start):
                raise RuntimeError(f"episode {episode} history discontinuity at {index}")
            requested = float(row["requested_normalized_target"])
            next_observation = np.asarray(row["next_observation"], dtype=np.float32)
            next_history = ContinuousOrderedHistory(13, HISTORY_STEPS)
            next_history.observations[:] = history.observations
            next_history.previous_actions[:] = history.previous_actions
            next_history.valid[:] = history.valid
            next_history.append(next_observation, requested)
            next_applied = float(
                ActionContract(no_gaze._no_gaze_config().action_profile)
                .residual_to_normalized([float(row["executed_delta_k"])])[0]
            )
            role_counts[str(row["replay_role"])] += 1
            if bool(row["tracking_target_replay_eligible"]):
                replay.add(
                    observations=state[0],
                    previous_actions=state[1],
                    valid=state[2],
                    action=requested,
                    current_applied_action=previous_applied,
                    next_observations=next_history.observations.copy(),
                    next_previous_actions=next_history.previous_actions.copy(),
                    next_valid=next_history.valid.copy(),
                    next_applied_action=next_applied,
                    tracking_signed_margin=float(row["tracking_target_signed_margin"]),
                    therapeutic_reward=float(row["therapeutic_reward"]),
                    mode=TaskMode(str(row["mode"])),
                    next_mode=TaskMode(str(row["next_mode"])),
                    terminated=False,
                    cell_key=level,
                )
            previous_applied = next_applied
            history = next_history
    if len(replay) != 4_428:
        raise RuntimeError(f"expected 4428 matched rows, reconstructed {len(replay)}")
    return replay, {
        "episodes": len(levels),
        "transitions": len(replay),
        "counts_by_level": replay.counts_by_cell(),
        "logged_roles_for_audit_only": dict(role_counts),
        "roles_used_for_sampling": False,
        "mechanical_match_to_frozen_B_previously_verified": mechanical_match,
    }


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    checkpoint = torch.load(B_CHECKPOINT, map_location="cpu", weights_only=False)
    config = legacy72.approved_simulation_config("A")
    learner = DeviceGazeProcessorTaskFirstSAC(
        base_training_state=checkpoint["learner"],
        action_contract=ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping),
        seed=legacy72.TRAIN_SEED,
        gamma=common.TIMING.learner_gamma,
        hidden_dim=48,
        device="cuda",
    )
    replay, reconstruction = _reconstruct()
    snapshots = []
    for _ in range(UPDATES):
        result = learner.update(replay.sample_equal(1))
        if not result.all_finite:
            raise RuntimeError("gaze processor produced a non-finite update")
        if learner.update_count in {1, UPDATES} or learner.update_count % 480 == 0:
            snapshots.append({"update": learner.update_count, **asdict(result)})
    exposure = replay.exposure[: len(replay)]
    trained = output / "gaze_input_processor_small_a.checkpoint.pt"
    torch.save(
        {
            "condition": "A_single_processed_gaze_input",
            "base_B_checkpoint": str(B_CHECKPOINT.resolve()),
            "observation_dim": 13,
            "updates": learner.update_count,
            "learner": learner.state_dict(),
        },
        trained,
    )
    report = {
        "scope": "A-only processed-gaze input columns on matched B samples",
        "attachment": "single processed input; no Actor or Critic output residuals",
        "base_B_unchanged": True,
        "reconstruction": reconstruction,
        "updates": learner.update_count,
        "update_snapshots": snapshots,
        "sampling": {
            "sampler": "frozen_B_natural_equal_level",
            "role_rotation": False,
            "total_draws": int(exposure.sum()),
            "minimum_exposure": int(exposure.min()),
            "median_exposure": float(np.median(exposure)),
            "maximum_exposure": int(exposure.max()),
            "zero_exposure_count": int(np.sum(exposure == 0)),
        },
        "checkpoint": str(trained.resolve()),
    }
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output.resolve()), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
