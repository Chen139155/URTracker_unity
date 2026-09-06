"""Train only A's gaze input columns on the passed matched exploration set."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousOrderedHistory,
    ContinuousTaskFirstBatch,
    EqualCellContinuousReplay,
)
from v10_candidates.gaze_processor_task_first_sac import (  # noqa: E402
    DeviceGazeProcessorTaskFirstSAC,
    MECHANICAL_OBSERVATION_DIM,
)


SOURCE = ROOT / "reports" / "E14_V10_10HZ_MATCHED_COMPLETE_EXPLORATION_20260813"
B_CHECKPOINT = (
    ROOT / "reports" / "E9_V10_10HZ_TWO_STAGE_SMALL_AB_20260813"
    / "B" / "small_policy.checkpoint.pt"
)
UPDATES = 2_880
PER_CELL = 1
HISTORY_STEPS = 40
APPROVED_COVERAGE_EXCEPTIONS: tuple[str, ...] = ()
CHECKPOINT_CONDITION = "A_single_processed_gaze_input_matched_exploration"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CyclicNaturalReplay(EqualCellContinuousReplay):
    """Equal-cell shuffled cycles with no gaze-role selection or weighting."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.cycles = {cell: [] for cell in self.declared_cells}
        self.exposure = np.zeros(self.capacity, dtype=np.int64)
        self.last_indices = np.empty(0, dtype=np.int64)

    def _next(self, cell: str) -> int:
        cycle = self.cycles[cell]
        if not cycle:
            eligible = np.flatnonzero(self.cell_keys[: self._size] == cell)
            if not len(eligible):
                raise ValueError(f"replay cell has no transitions: {cell}")
            cycle.extend(int(value) for value in eligible[self._rng.permutation(len(eligible))])
        return cycle.pop()

    def sample_equal(self, per_cell: int = 1) -> ContinuousTaskFirstBatch:
        if per_cell <= 0:
            raise ValueError("per-cell batch size must be positive")
        chosen = np.asarray(
            [
                self._next(cell)
                for cell in self.declared_cells
                for _ in range(per_cell)
            ],
            dtype=np.int64,
        )
        order = self._rng.permutation(len(chosen))
        indices = chosen[order]
        self.last_indices = indices
        self.exposure[indices] += 1
        repeated_cells = tuple(
            cell for cell in self.declared_cells for _ in range(per_cell)
        )
        keys = tuple(repeated_cells[int(value)] for value in order)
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


def _rows(shard: str) -> list[dict[str, Any]]:
    with gzip.open(Path(shard) / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != common.TIMING.episode_decisions:
        raise RuntimeError("matched episode has the wrong decision count")
    return rows


def _reconstruct(report: dict[str, Any]) -> tuple[CyclicNaturalReplay, dict[str, Any]]:
    sessions = report["sessions"]
    levels = tuple(sorted({str(row["episode"]["cell_key"]) for row in sessions}))
    if len(levels) != 6:
        raise RuntimeError("matched replay must contain exactly six ability/branch cells")
    expected = len(sessions) * common.TIMING.replay_decisions
    replay = CyclicNaturalReplay(
        13, HISTORY_STEPS, levels, capacity=expected, seed=legacy72.TRAIN_SEED
    )
    roles: Counter[str] = Counter()
    episode_counts: Counter[str] = Counter()
    config = legacy72.approved_simulation_config("A")
    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    for session in sessions:
        rows = _rows(session["shard"])
        level = str(session["episode"]["cell_key"])
        episode_counts[level] += 1
        history = ContinuousOrderedHistory(13, HISTORY_STEPS)
        history.append(np.asarray(rows[0]["start_observation"], dtype=np.float32), None)
        previous_applied = 0.0
        for index, row in enumerate(rows):
            state = history.snapshot()
            if not np.array_equal(state[0][-1], np.asarray(row["start_observation"], dtype=np.float32)):
                raise RuntimeError(f"history discontinuity at episode {session['spec']['episode_index']} decision {index}")
            requested = float(row["requested_normalized_target"])
            next_observation = np.asarray(row["next_observation"], dtype=np.float32)
            next_history = ContinuousOrderedHistory(13, HISTORY_STEPS)
            next_history.observations[:] = history.observations
            next_history.previous_actions[:] = history.previous_actions
            next_history.valid[:] = history.valid
            next_history.append(next_observation, requested)
            next_applied = float(contract.residual_to_normalized([float(row["executed_delta_k"])])[0])
            roles[str(row["replay_role"])] += 1
            if bool(row["tracking_target_replay_eligible"]):
                replay.add(
                    observations=state[0], previous_actions=state[1], valid=state[2],
                    action=requested, current_applied_action=previous_applied,
                    next_observations=next_history.observations.copy(),
                    next_previous_actions=next_history.previous_actions.copy(),
                    next_valid=next_history.valid.copy(), next_applied_action=next_applied,
                    tracking_signed_margin=float(row["tracking_target_signed_margin"]),
                    therapeutic_reward=float(row["therapeutic_reward"]),
                    mode=TaskMode(str(row["mode"])), next_mode=TaskMode(str(row["next_mode"])),
                    terminated=False, cell_key=level,
                )
            previous_applied = next_applied
            history = next_history
    if len(replay) != expected:
        raise RuntimeError(f"expected {expected} transitions, reconstructed {len(replay)}")
    if roles["gaze_actionable"] <= 0 or roles["gaze_consequence"] <= 0:
        raise RuntimeError("pre-update gaze roles are absent from the real runner traces")
    return replay, {
        "episodes": len(sessions),
        "transitions": len(replay),
        "episodes_by_level": dict(episode_counts),
        "transitions_by_level": replay.counts_by_cell(),
        "logged_roles_for_coverage_only": dict(roles),
        "roles_used_for_sampling": False,
    }


def _module_preserves_base(a_state: dict[str, torch.Tensor], b_state: dict[str, torch.Tensor]) -> bool:
    for name, b_value in b_state.items():
        if name != "recurrent.weight_ih_l0":
            if not torch.equal(a_state[name].cpu(), b_value.cpu()):
                return False
            continue
        a_value = a_state[name].cpu()
        b_value = b_value.cpu()
        if not torch.equal(a_value[:, :MECHANICAL_OBSERVATION_DIM], b_value[:, :MECHANICAL_OBSERVATION_DIM]):
            return False
        if not torch.equal(a_value[:, -1], b_value[:, -1]):
            return False
    return True


def _twin_preserves_base(a_module: Any, b_state: dict[str, torch.Tensor]) -> bool:
    for stem, critic in (("first", a_module.first), ("second", a_module.second)):
        source = {name.removeprefix(f"{stem}."): value for name, value in b_state.items() if name.startswith(f"{stem}.")}
        if not _module_preserves_base(critic.core.state_dict(), source):
            return False
    return True


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    coverage = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    failed_coverage = tuple(
        sorted(name for name, passed in coverage.get("gates", {}).items() if not passed)
    )
    approved_exceptions = tuple(sorted(APPROVED_COVERAGE_EXCEPTIONS))
    if failed_coverage != approved_exceptions:
        raise RuntimeError(
            "matched exploration coverage failures do not exactly match the "
            f"approved exceptions: failures={failed_coverage}, "
            f"approved={approved_exceptions}"
        )
    before_hash = _sha256(B_CHECKPOINT)
    checkpoint = torch.load(B_CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint.get("condition") != "B" or int(checkpoint.get("observation_dim", -1)) != 12:
        raise RuntimeError("base checkpoint is not the registered 12-D B")
    output.mkdir(parents=True)
    replay, reconstruction = _reconstruct(coverage)
    config = legacy72.approved_simulation_config("A")
    learner = DeviceGazeProcessorTaskFirstSAC(
        base_training_state=checkpoint["learner"],
        action_contract=ActionContract(
            config.action_profile,
            parameter_mapping=config.impedance_parameter_mapping,
        ),
        seed=legacy72.TRAIN_SEED,
        gamma=common.TIMING.learner_gamma,
        hidden_dim=48,
        device="cuda",
    )
    updates = []
    for _ in range(UPDATES):
        result = learner.update(replay.sample_equal(PER_CELL))
        if not result.all_finite:
            raise RuntimeError("small A produced a non-finite update")
        if learner.update_count in {1, UPDATES} or learner.update_count % 480 == 0:
            updates.append({"update": learner.update_count, **asdict(result)})
    base = checkpoint["learner"]
    preservation = {
        "actor": _module_preserves_base(learner.actor.core.state_dict(), base["actor"]),
        "tracking_online": _twin_preserves_base(learner.tracking_critics, base["tracking_critics"]),
        "therapeutic_online": _twin_preserves_base(learner.therapeutic_critics, base["therapeutic_critics"]),
        "tracking_target": _twin_preserves_base(learner.target_tracking_critics, base["target_tracking_critics"]),
        "therapeutic_target": _twin_preserves_base(learner.target_therapeutic_critics, base["target_therapeutic_critics"]),
    }
    if not all(preservation.values()):
        raise RuntimeError("a copied B tensor changed during input-only A training")
    exposure = replay.exposure[: len(replay)]
    trained = output / "matched_exploration_small_a.checkpoint.pt"
    torch.save(
        {
            "condition": CHECKPOINT_CONDITION,
            "base_B_checkpoint": str(B_CHECKPOINT.resolve()),
            "base_B_checkpoint_sha256": before_hash,
            "observation_dim": 13,
            "updates": learner.update_count,
            "learner": learner.state_dict(),
        },
        trained,
    )
    report = {
        "scope": "small input-only A on matched complete exploration",
        "coverage_report": str((SOURCE / "report.json").resolve()),
        "pre_update_coverage_asserted": True,
        "historical_coverage_all_passed": bool(coverage.get("all_passed")),
        "approved_coverage_exceptions": list(approved_exceptions),
        "base_B_checkpoint_sha256_before": before_hash,
        "base_B_checkpoint_sha256_after": _sha256(B_CHECKPOINT),
        "reconstruction": reconstruction,
        "updates": learner.update_count,
        "update_snapshots": updates,
        "copied_B_tensor_preservation": preservation,
        "sampling": {
            "sampler": "equal_cell_shuffled_natural_cycles",
            "per_cell_per_minibatch": PER_CELL,
            "role_selection": False,
            "total_draws": int(exposure.sum()),
            "minimum_exposure": int(exposure.min()),
            "median_exposure": float(np.median(exposure)),
            "maximum_exposure": int(exposure.max()),
            "zero_exposure_count": int(np.sum(exposure == 0)),
        },
        "checkpoint": str(trained.resolve()),
        "all_passed": bool(
            learner.update_count == UPDATES
            and all(preservation.values())
            and _sha256(B_CHECKPOINT) == before_hash
            and np.sum(exposure == 0) == 0
        ),
    }
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(json.dumps({
        "updates": report["updates"],
        "sampling": report["sampling"],
        "preservation": report["copied_B_tensor_preservation"],
        "all_passed": report["all_passed"],
    }, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
