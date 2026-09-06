"""Train the approved A-only learned gaze-history therapeutic value adapter."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import argparse
import copy
import gzip
import hashlib
import json
from math import isclose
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
from v10_candidates.learned_gaze_history_task_first_sac import (  # noqa: E402
    DeviceLearnedGazeHistoryTaskFirstSAC,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


SOURCE = ROOT / "reports" / "E15_V10_10HZ_A_ONLY_GAZE_RESPONSE_COLLECTION_20260813"
OUTPUT_DEFAULT = ROOT / "reports" / "E16_V10_10HZ_LEARNED_GAZE_HISTORY_SMALL_A_20260813"
HISTORY_STEPS = 40
DELAY_STEPS = 20
PASSES = 8
PER_CELL = 16


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(shard: str) -> list[dict[str, Any]]:
    with gzip.open(Path(shard) / "decision.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != common.TIMING.episode_decisions:
        raise RuntimeError("source episode has the wrong decision count")
    return rows


class ExactPassReplay(EqualCellContinuousReplay):
    """Equal-cell shuffled passes; every stable window is exposed once per pass."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cycles = {cell: [] for cell in self.declared_cells}
        self.exposure = np.zeros(self.capacity, dtype=np.int64)

    def reset_pass(self) -> None:
        if any(self._cycles[cell] for cell in self.declared_cells):
            raise RuntimeError("a new pass cannot start before the current pass is empty")
        for cell in self.declared_cells:
            eligible = np.flatnonzero(self.cell_keys[: self._size] == cell)
            self._cycles[cell] = [
                int(value) for value in eligible[self._rng.permutation(len(eligible))]
            ]

    def sample_pass_batch(self, per_cell: int) -> ContinuousTaskFirstBatch:
        chosen: list[int] = []
        keys: list[str] = []
        for cell in self.declared_cells:
            if len(self._cycles[cell]) < per_cell:
                raise RuntimeError("pass batch would wrap or duplicate a stable window")
            for _ in range(per_cell):
                chosen.append(self._cycles[cell].pop())
                keys.append(cell)
        order = self._rng.permutation(len(chosen))
        indices = np.asarray(chosen, dtype=np.int64)[order]
        shuffled_keys = tuple(keys[int(value)] for value in order)
        self.exposure[indices] += 1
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
            cell_keys=shuffled_keys,
        )

    def pass_empty(self) -> bool:
        return all(not self._cycles[cell] for cell in self.declared_cells)


def _histories(rows: list[dict[str, Any]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    history = ContinuousOrderedHistory(13, HISTORY_STEPS)
    history.append(np.asarray(rows[0]["start_observation"], dtype=np.float32), None)
    result = []
    for index, row in enumerate(rows):
        state = history.snapshot()
        if not np.array_equal(
            state[0][-1], np.asarray(row["start_observation"], dtype=np.float32)
        ):
            raise RuntimeError(f"history discontinuity at decision {index}")
        result.append(state)
        history.append(
            np.asarray(row["next_observation"], dtype=np.float32),
            float(row["requested_normalized_target"]),
        )
    result.append(history.snapshot())
    return result


def _reconstruct(
    report: dict[str, Any], contract: ActionContract, gamma: float
) -> tuple[ExactPassReplay, dict[str, Any]]:
    sessions = report["sessions"]
    cells = tuple(sorted({str(row["episode"]["cell_key"]) for row in sessions}))
    if len(cells) != 6:
        raise RuntimeError("the delayed-return replay requires exactly six cells")
    staged: list[dict[str, Any]] = []
    stable_by_cell: Counter[str] = Counter()
    windows_with_gaze_by_cell: Counter[str] = Counter()
    for session in sessions:
        rows = _rows(session["shard"])
        histories = _histories(rows)
        cell = str(session["episode"]["cell_key"])
        eligible_starts: list[int] = []
        for start in range(len(rows) - DELAY_STEPS):
            window = rows[start : start + DELAY_STEPS]
            if not all(bool(row["tracking_target_replay_eligible"]) for row in window):
                continue
            action = float(window[0]["requested_normalized_target"])
            if not all(
                isclose(
                    float(row["requested_normalized_target"]),
                    action,
                    rel_tol=0.0,
                    abs_tol=1e-7,
                )
                for row in window
            ):
                continue
            eligible_starts.append(start)
        # Every completed E15 episode has at least 12 stable windows. Select
        # exactly 12 without replacement using only episode identity and action
        # stability; gaze, response and reward never affect eligibility or the
        # frozen permutation. This keeps all patient episodes equally weighted.
        if len(eligible_starts) < 12:
            raise RuntimeError(
                f"episode {session['spec']['episode_index']} has fewer than 12 "
                "stable two-second windows"
            )
        selector = np.random.default_rng(
            legacy72.TRAIN_SEED + int(session["spec"]["episode_index"])
        )
        selected_starts = sorted(
            int(eligible_starts[index])
            for index in selector.permutation(len(eligible_starts))[:12]
        )
        for start in selected_starts:
            window = rows[start : start + DELAY_STEPS]
            action = float(window[0]["requested_normalized_target"])
            reward = float(
                sum(
                    (gamma**offset) * float(row["therapeutic_reward"])
                    for offset, row in enumerate(window)
                )
            )
            previous_applied = (
                0.0
                if start == 0
                else float(
                    contract.residual_to_normalized(
                        [float(rows[start - 1]["executed_delta_k"])]
                    )[0]
                )
            )
            next_applied = float(
                contract.residual_to_normalized(
                    [float(window[-1]["executed_delta_k"])]
                )[0]
            )
            state = histories[start]
            next_state = histories[start + DELAY_STEPS]
            staged.append(
                {
                    "observations": state[0],
                    "previous_actions": state[1],
                    "valid": state[2],
                    "action": action,
                    "current_applied_action": previous_applied,
                    "next_observations": next_state[0],
                    "next_previous_actions": next_state[1],
                    "next_valid": next_state[2],
                    "next_applied_action": next_applied,
                    "tracking_signed_margin": float(
                        rows[start]["tracking_target_signed_margin"]
                    ),
                    "therapeutic_reward": reward,
                    "mode": TaskMode(str(rows[start]["mode"])),
                    "next_mode": TaskMode(str(rows[start + DELAY_STEPS]["mode"])),
                    "terminated": False,
                    "cell_key": cell,
                }
            )
            stable_by_cell[cell] += 1
            if np.any(state[0][:, 0] >= 0.35) or np.any(next_state[0][:, 0] >= 0.35):
                windows_with_gaze_by_cell[cell] += 1
    counts = tuple(stable_by_cell[cell] for cell in cells)
    if not counts or len(set(counts)) != 1:
        raise RuntimeError(f"stable-window cells are not exactly balanced: {stable_by_cell}")
    if counts[0] <= 0 or counts[0] % PER_CELL:
        raise RuntimeError(
            f"stable windows per cell must be positive and divisible by {PER_CELL}: {counts[0]}"
        )
    capacity = len(staged)
    replay = ExactPassReplay(
        13,
        HISTORY_STEPS,
        cells,
        capacity=capacity,
        seed=legacy72.TRAIN_SEED,
    )
    for row in staged:
        replay.add(**row)
    if any(windows_with_gaze_by_cell[cell] <= 0 for cell in cells):
        raise RuntimeError("every cell must contain stable delayed-return gaze history")
    return replay, {
        "source_sessions": len(sessions),
        "stable_two_second_windows": len(replay),
        "windows_per_cell": dict(stable_by_cell),
        "windows_with_gaze_history_per_cell": dict(windows_with_gaze_by_cell),
        "delay_steps": DELAY_STEPS,
        "delay_seconds": 2.0,
        "base_gamma": gamma,
        "bootstrap_gamma": gamma**DELAY_STEPS,
    }


def _states_equal(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> bool:
    return left.keys() == right.keys() and all(
        torch.equal(left[name].cpu(), right[name].cpu()) for name in left
    )


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    source_report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    b_checkpoint = Path(source_report["condition_B_checkpoint"])
    before_hash = _sha256(b_checkpoint)
    if before_hash != source_report["condition_B_checkpoint_sha256_after"]:
        raise RuntimeError("the frozen B checkpoint hash no longer matches E15")
    checkpoint = torch.load(b_checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("condition") != "B" or int(checkpoint.get("observation_dim", -1)) != 12:
        raise RuntimeError("the E15 source does not reference a true 12-D condition B")
    config = legacy72.approved_simulation_config("A")
    action_contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    base_gamma = float(common.TIMING.learner_gamma)
    replay, reconstruction = _reconstruct(source_report, action_contract, base_gamma)
    preflight = {
        "source_144_sessions_complete": len(source_report["sessions"]) == 144,
        "source_finite_and_force_limit_gates_retained": bool(
            source_report["gates"]["exact_144_complete_finite_sessions"]
            and source_report["gates"]["zero_force_limit_events"]
        ),
        "gaze_actionable_nonzero": int(
            source_report["replay_role_totals"].get("gaze_actionable", 0)
        ) > 0,
        "gaze_consequence_nonzero": int(
            source_report["replay_role_totals"].get("gaze_consequence", 0)
        ) > 0,
        "six_equal_stable_window_cells": len(
            set(reconstruction["windows_per_cell"].values())
        ) == 1,
        "every_cell_has_gaze_history": all(
            value > 0
            for value in reconstruction["windows_with_gaze_history_per_cell"].values()
        ),
        "frozen_B_hash_matches": _sha256(b_checkpoint) == before_hash,
    }
    assert_patient_specific_primary_gates(preflight)
    if not all(preflight.values()):
        raise RuntimeError(f"pre-update delayed-return gates failed: {preflight}")

    learner = DeviceLearnedGazeHistoryTaskFirstSAC(
        base_training_state=checkpoint["learner"],
        action_contract=action_contract,
        seed=legacy72.TRAIN_SEED,
        gamma=base_gamma**DELAY_STEPS,
        hidden_dim=48,
        adapter_hidden_dim=32,
        device="cuda",
    )
    frozen_before = copy.deepcopy(learner.frozen_base_states())
    output.mkdir(parents=True)
    snapshots = []
    windows_per_cell = next(iter(reconstruction["windows_per_cell"].values()))
    updates_per_pass = windows_per_cell // PER_CELL
    for pass_index in range(PASSES):
        replay.reset_pass()
        for _ in range(updates_per_pass):
            result = learner.update(replay.sample_pass_batch(PER_CELL))
            if not result.all_finite:
                raise RuntimeError("learned gaze-history adapter produced a non-finite update")
            if learner.update_count in {1, PASSES * updates_per_pass} or (
                learner.update_count % max(1, updates_per_pass) == 0
            ):
                snapshots.append(
                    {"pass": pass_index + 1, "update": learner.update_count, **asdict(result)}
                )
        if not replay.pass_empty():
            raise RuntimeError("a shuffled stable-window pass ended with unused rows")
    frozen_after = learner.frozen_base_states()
    preservation = {
        name: _states_equal(frozen_before[name], frozen_after[name])
        for name in frozen_before
    }
    exposure = replay.exposure[: len(replay)]
    training_gates = {
        "all_frozen_B_tensors_unchanged": all(preservation.values()),
        "B_checkpoint_hash_unchanged": _sha256(b_checkpoint) == before_hash,
        "every_stable_window_exposed_exactly_eight_times": bool(
            np.all(exposure == PASSES)
        ),
        "finite_updates_completed": learner.update_count == PASSES * updates_per_pass,
    }
    assert_patient_specific_primary_gates(training_gates)
    if not all(training_gates.values()):
        raise RuntimeError(f"training integrity gates failed: {training_gates}")
    checkpoint_path = output / "learned_gaze_history_small_a.checkpoint.pt"
    torch.save(
        {
            "condition": "A_learned_gaze_history_therapeutic_value_adapter",
            "base_B_checkpoint": str(b_checkpoint.resolve()),
            "base_B_checkpoint_sha256": before_hash,
            "observation_dim": 13,
            "history_steps": HISTORY_STEPS,
            "delayed_return_steps": DELAY_STEPS,
            "updates": learner.update_count,
            "learner": learner.state_dict(),
        },
        checkpoint_path,
    )
    report = {
        "scope": "small A learned gaze-history therapeutic value adapter",
        "contract": str(
            (ROOT / "docs" / "V10_10HZ_LEARNED_GAZE_HISTORY_ADAPTER_CONTRACT.md").resolve()
        ),
        "source": str(SOURCE.resolve()),
        "B_modified_or_retrained": False,
        "B_checkpoint_sha256_before": before_hash,
        "B_checkpoint_sha256_after": _sha256(b_checkpoint),
        "reconstruction": reconstruction,
        "preflight_gates": preflight,
        "updates": learner.update_count,
        "update_snapshots": snapshots,
        "frozen_B_tensor_preservation": preservation,
        "sampling": {
            "natural_equal_cell_shuffled_passes": PASSES,
            "gaze_roles_used_for_sampling": False,
            "minimum_exposure": int(exposure.min()),
            "median_exposure": float(np.median(exposure)),
            "maximum_exposure": int(exposure.max()),
            "zero_exposure_count": int(np.sum(exposure == 0)),
        },
        "training_gates": training_gates,
        "all_passed": all(preflight.values()) and all(training_gates.values()),
        "checkpoint": str(checkpoint_path.resolve()),
    }
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
                "reconstruction": report["reconstruction"],
                "updates": report["updates"],
                "sampling": report["sampling"],
                "training_gates": report["training_gates"],
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
