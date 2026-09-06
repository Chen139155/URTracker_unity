"""Train only A's approved four-second delayed-feasibility twin Critics."""

from __future__ import annotations

import argparse
import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_10hz_common as common  # noqa: E402
import train_v10_10hz_learned_gaze_history_small_a as history  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.delayed_feasible_gaze_task_first_sac import (  # noqa: E402
    DELAYED_HORIZON_STEPS,
    DeviceDelayedFeasibleGazeTaskFirstSAC,
    absolute_delayed_tracking_exceedance,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)
from v10_env.approved_simulation import assert_approved_simulation_config  # noqa: E402


SOURCE = ROOT / "reports" / "E15_V10_10HZ_A_ONLY_GAZE_RESPONSE_COLLECTION_20260813"
CURRENT_A = (
    ROOT
    / "reports"
    / "GAZE_CAUSAL_RETURN_SMALL_A_20260814"
    / "paired_gaze_causal_small_a.checkpoint.pt"
)
CURRENT_A_REPORT = CURRENT_A.parent / "training_report.json"
CONTRACT = ROOT / "docs" / "V10_GAZE_DELAYED_FEASIBILITY_PROCESSOR_PROPOSAL.md"
OUTPUT_DEFAULT = ROOT / "reports" / "GAZE_DELAYED_FEASIBILITY_SMALL_A_20260814"
CHECKPOINT_FILENAME = "delayed_feasibility_small_a.checkpoint.pt"
CONDITION_NAME = "A_delayed_feasible_paired_causal_gaze"
SCOPE_NAME = "small A-only absolute delayed-feasibility training"
PASSES = 2
PER_CELL = 48
EXPECTED_TRANSITIONS = 30_240
EXPECTED_PER_CELL = 5_040
EXPECTED_SESSIONS = 144


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _states_equal(
    left: dict[str, dict[str, torch.Tensor]],
    right: dict[str, dict[str, torch.Tensor]],
) -> bool:
    return left.keys() == right.keys() and all(
        left[section].keys() == right[section].keys()
        and all(
            torch.equal(left[section][name].cpu(), right[section][name].cpu())
            for name in left[section]
        )
        for section in left
    )


def reconstruct_delayed_replay(
    source_report: dict[str, Any], contract: ActionContract
) -> tuple[history.ExactPassReplay, dict[str, Any]]:
    sessions = source_report["sessions"]
    cells = tuple(sorted({str(row["episode"]["cell_key"]) for row in sessions}))
    if len(sessions) != EXPECTED_SESSIONS or len(cells) != 6:
        raise RuntimeError(
            "delayed replay requires the declared sessions and six cells"
        )
    replay = history.ExactPassReplay(
        13,
        common.TIMING.history_steps,
        cells,
        capacity=EXPECTED_TRANSITIONS,
        seed=legacy72.TRAIN_SEED,
    )
    target_counts: Counter[str] = Counter()
    feasible_counts: Counter[str] = Counter()
    infeasible_counts: Counter[str] = Counter()
    action_bins: dict[str, set[int]] = {cell: set() for cell in cells}
    target_values: list[float] = []
    for session in sessions:
        rows = history._rows(session["shard"])
        histories = history._histories(rows)
        cell = str(session["episode"]["cell_key"])
        for start in range(len(rows) - DELAYED_HORIZON_STEPS):
            state = histories[start]
            next_state = histories[start + DELAYED_HORIZON_STEPS]
            target = absolute_delayed_tracking_exceedance(
                np.asarray(
                    [
                        row["block_median_tracking_error_m"]
                        for row in rows[
                            start : start + DELAYED_HORIZON_STEPS
                        ]
                    ],
                    dtype=np.float64,
                )
            )
            action = float(rows[start]["requested_normalized_target"])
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
                    [
                        float(
                            rows[start + DELAYED_HORIZON_STEPS - 1][
                                "executed_delta_k"
                            ]
                        )
                    ]
                )[0]
            )
            replay.add(
                observations=state[0],
                previous_actions=state[1],
                valid=state[2],
                action=action,
                current_applied_action=previous_applied,
                next_observations=next_state[0],
                next_previous_actions=next_state[1],
                next_valid=next_state[2],
                next_applied_action=next_applied,
                tracking_signed_margin=target,
                therapeutic_reward=0.0,
                mode=TaskMode(str(rows[start]["mode"])),
                next_mode=TaskMode(
                    str(rows[start + DELAYED_HORIZON_STEPS]["mode"])
                ),
                terminated=False,
                cell_key=cell,
            )
            target_counts[cell] += 1
            if target <= 0.0:
                feasible_counts[cell] += 1
            else:
                infeasible_counts[cell] += 1
            target_values.append(target)
            action_bins[cell].add(int(np.rint(action / 0.025)))
    return replay, {
        "source_sessions": len(sessions),
        "transition_count": len(replay),
        "horizon_steps": DELAYED_HORIZON_STEPS,
        "horizon_seconds": DELAYED_HORIZON_STEPS * common.TIMING.decision_seconds,
        "target_definition": "max_4s_block_median_error_exceedance_over_20mm",
        "target_counts_by_cell": dict(target_counts),
        "feasible_counts_by_cell": dict(feasible_counts),
        "infeasible_counts_by_cell": dict(infeasible_counts),
        "action_bin_counts_by_cell": {
            cell: len(action_bins[cell]) for cell in cells
        },
        "target_minimum": float(np.min(target_values)),
        "target_median": float(np.median(target_values)),
        "target_maximum": float(np.max(target_values)),
        "network_receives_ability_branch_or_future": False,
    }


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available():
        raise RuntimeError("approved delayed-feasibility small run requires CUDA")
    source_report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    current_report = json.loads(CURRENT_A_REPORT.read_text(encoding="utf-8"))
    current_checkpoint = torch.load(CURRENT_A, map_location="cpu", weights_only=False)
    b_path = Path(current_checkpoint["base_B_checkpoint"])
    b_hash_before = _sha256(b_path)
    a_hash_before = _sha256(CURRENT_A)
    b_checkpoint = torch.load(b_path, map_location="cpu", weights_only=False)
    config = legacy72.approved_simulation_config("A")
    simulation_config = assert_approved_simulation_config(config, "A")
    action_contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    replay, reconstruction = reconstruct_delayed_replay(
        source_report, action_contract
    )
    counts = reconstruction["target_counts_by_cell"]
    preflight = {
        "approved_contract_present": CONTRACT.is_file(),
        "current_causal_A_training_integrity_passed": bool(
            current_report["all_passed"]
        ),
        "exact_declared_complete_source_sessions": (
            len(source_report["sessions"]) == EXPECTED_SESSIONS
        ),
        "exact_declared_complete_four_second_targets": (
            len(replay) == EXPECTED_TRANSITIONS
        ),
        "six_equal_cells": len(counts) == 6 and set(counts.values()) == {EXPECTED_PER_CELL},
        "both_target_signs_in_every_cell": all(
            reconstruction["feasible_counts_by_cell"][cell] > 0
            and reconstruction["infeasible_counts_by_cell"][cell] > 0
            for cell in counts
        ),
        "broad_continuous_action_support_in_every_cell": all(
            value >= 70
            for value in reconstruction["action_bin_counts_by_cell"].values()
        ),
        "no_ability_branch_or_future_network_input": not bool(
            reconstruction["network_receives_ability_branch_or_future"]
        ),
        "B_checkpoint_hash_matches_current_A": (
            b_hash_before == current_checkpoint["base_B_checkpoint_sha256"]
        ),
    }
    assert_patient_specific_primary_gates(preflight)
    output.mkdir(parents=True)
    (output / "preflight.json").write_text(
        json.dumps(
            {
                "scope": "zero-update delayed-feasibility target preflight",
                "reconstruction": reconstruction,
                "gates": preflight,
                "all_passed": all(preflight.values()),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    if not all(preflight.values()):
        raise RuntimeError(f"delayed feasibility preflight failed: {preflight}")

    learner = DeviceDelayedFeasibleGazeTaskFirstSAC(
        base_training_state=b_checkpoint["learner"],
        action_contract=action_contract,
        seed=legacy72.TRAIN_SEED,
        gamma=float(common.TIMING.learner_gamma) ** DELAYED_HORIZON_STEPS,
        hidden_dim=48,
        adapter_hidden_dim=32,
        delayed_hidden_dim=32,
        device="cuda",
    )
    learner.load_causal_state(current_checkpoint["learner"])
    parent_before = copy.deepcopy(learner.frozen_parent_states())
    snapshots = []
    started = time.perf_counter()
    expected_updates_per_pass = EXPECTED_PER_CELL // PER_CELL
    expected_updates = PASSES * expected_updates_per_pass
    update_index = 0
    for pass_index in range(PASSES):
        replay.reset_pass()
        while not replay.pass_empty():
            update_index += 1
            result = learner.update_delayed_feasibility(
                replay.sample_pass_batch(PER_CELL)
            )
            if not result.all_finite:
                raise RuntimeError("delayed-feasibility Critic produced a non-finite update")
            if update_index in (1, expected_updates_per_pass, expected_updates):
                snapshots.append(
                    {"pass": pass_index + 1, "update": update_index, **result.__dict__}
                )
    elapsed = time.perf_counter() - started
    parent_after = learner.frozen_parent_states()
    exposure = replay.exposure[: len(replay)]
    training_gates = {
        "exact_declared_updates": update_index == expected_updates,
        "every_transition_exposed_exactly_twice": bool(np.all(exposure == PASSES)),
        "all_frozen_B_and_causal_A_tensors_unchanged": _states_equal(
            parent_before, parent_after
        ),
        "B_checkpoint_hash_unchanged": _sha256(b_path) == b_hash_before,
        "causal_A_checkpoint_hash_unchanged": _sha256(CURRENT_A) == a_hash_before,
    }
    assert_patient_specific_primary_gates(training_gates)
    if not all(training_gates.values()):
        raise RuntimeError(f"delayed feasibility training integrity failed: {training_gates}")
    checkpoint_path = output / CHECKPOINT_FILENAME
    torch.save(
        {
            "condition": CONDITION_NAME,
            "project": "V10",
            "observation_dim": 13,
            "base_B_checkpoint": str(b_path.resolve()),
            "base_B_checkpoint_sha256": b_hash_before,
            "base_causal_A_checkpoint": str(CURRENT_A.resolve()),
            "base_causal_A_checkpoint_sha256": a_hash_before,
            "simulation_config": simulation_config["effective"],
            "learner": learner.state_dict(),
            "passes": PASSES,
            "training_seed": legacy72.TRAIN_SEED,
        },
        checkpoint_path,
    )
    report = {
        "scope": SCOPE_NAME,
        "contract": str(CONTRACT.resolve()),
        "simulation_config": simulation_config,
        "source_report": str((SOURCE / "report.json").resolve()),
        "source_report_sha256": _sha256(SOURCE / "report.json"),
        "base_B_checkpoint": str(b_path.resolve()),
        "base_B_checkpoint_sha256": b_hash_before,
        "base_causal_A_checkpoint": str(CURRENT_A.resolve()),
        "base_causal_A_checkpoint_sha256": a_hash_before,
        "reconstruction": reconstruction,
        "preflight": preflight,
        "training": {
            "device": "cuda",
            "passes": PASSES,
            "per_cell_batch": PER_CELL,
            "updates_per_pass": expected_updates_per_pass,
            "total_updates": update_index,
            "elapsed_seconds": elapsed,
            "exposure_minimum": int(exposure.min()),
            "exposure_median": float(np.median(exposure)),
            "exposure_maximum": int(exposure.max()),
            "snapshots": snapshots,
        },
        "training_gates": training_gates,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "all_passed": all(preflight.values()) and all(training_gates.values()),
        "next_step": "frozen regression gate only",
    }
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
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
                "preflight": report["preflight"],
                "training": report["training"],
                "training_gates": report["training_gates"],
                "all_passed": report["all_passed"],
                "checkpoint": report["checkpoint"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
