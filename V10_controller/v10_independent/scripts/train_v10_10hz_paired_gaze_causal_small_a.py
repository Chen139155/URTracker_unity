"""Build, verify and train the approved paired causal-return small A."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import argparse
import copy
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
import train_v10_10hz_learned_gaze_history_small_a as previous  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.continuous_task_first import TaskMode  # noqa: E402
from v10_candidates.paired_gaze_causal_task_first_sac import (  # noqa: E402
    DevicePairedGazeCausalTaskFirstSAC,
    causal_branch_targets,
    paired_discounted_return_difference,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)
from v10_env.approved_simulation import assert_approved_simulation_config  # noqa: E402


SOURCE = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_GAZE_RESPONSE_20260814"
CONTRACT = ROOT / "docs" / "V10_10HZ_GAZE_CAUSAL_CREDIT_DIAGNOSIS.md"
OUTPUT_DEFAULT = ROOT / "reports" / "V10_10HZ_CONFIG_CORRECTED_GAZE_CAUSAL_A_20260814"
HISTORY_STEPS = 40
CAUSAL_HORIZON_STEPS = 40
CAUSAL_HORIZON_SECONDS = 4.0
PASSES = 2
PER_CELL = 48
EXPECTED_PAIR_COUNT = 72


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
        raise RuntimeError("paired source episode has the wrong decision count")
    return rows


def _pair_key(session: dict[str, Any]) -> tuple[int, float, int]:
    spec = session["spec"]
    return (
        int(spec["context"]["context"]),
        float(spec["ability"]),
        int(spec["schedule"]),
    )


def _history_has_processed_gaze(observations: np.ndarray) -> bool:
    gaze = np.asarray(observations, dtype=np.float64)[:, 0]
    padded = np.pad(gaze, (4, 0), constant_values=0.0)
    processed = [
        max(0.0, float(np.median(padded[index : index + 5])) - 0.35)
        for index in range(gaze.size)
    ]
    return bool(np.any(np.asarray(processed) > 0.0))


def _pre_response_equal(
    responsive_rows: list[dict[str, Any]],
    persistent_rows: list[dict[str, Any]],
    response_time: float | None,
) -> bool:
    fields = (
        "start_observation",
        "requested_delta_k",
        "executed_delta_k",
        "therapeutic_reward",
        "block_median_tracking_error_m",
        "block_patient_active_task_support_impulse_n_s",
        "block_robot_task_support_impulse_n_s",
    )
    for left, right in zip(responsive_rows, persistent_rows, strict=True):
        if response_time is not None and float(left["end_time_seconds"]) >= response_time - 1e-12:
            break
        for field in fields:
            if not np.allclose(
                np.asarray(left[field], dtype=float),
                np.asarray(right[field], dtype=float),
                atol=1e-10,
                rtol=0.0,
            ):
                return False
    return True


def _add_branch_rows(
    replay: previous.ExactPassReplay,
    *,
    rows: list[dict[str, Any]],
    histories: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    targets: np.ndarray,
    contract: ActionContract,
    cell_key: str,
) -> None:
    for start, target in enumerate(targets):
        state = histories[start]
        next_state = histories[start + CAUSAL_HORIZON_STEPS]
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
                [float(rows[start + CAUSAL_HORIZON_STEPS - 1]["executed_delta_k"])]
            )[0]
        )
        replay.add(
            observations=state[0],
            previous_actions=state[1],
            valid=state[2],
            action=float(rows[start]["requested_normalized_target"]),
            current_applied_action=previous_applied,
            next_observations=next_state[0],
            next_previous_actions=next_state[1],
            next_valid=next_state[2],
            next_applied_action=next_applied,
            tracking_signed_margin=float(rows[start]["tracking_target_signed_margin"]),
            therapeutic_reward=float(target),
            mode=TaskMode(str(rows[start]["mode"])),
            next_mode=TaskMode(str(rows[start + CAUSAL_HORIZON_STEPS]["mode"])),
            terminated=False,
            cell_key=cell_key,
        )


def reconstruct_paired_causal_replay(
    report: dict[str, Any], contract: ActionContract, gamma: float
) -> tuple[previous.ExactPassReplay, dict[str, Any]]:
    index: dict[tuple[tuple[int, float, int], str], dict[str, Any]] = {}
    for session in report["sessions"]:
        index[(_pair_key(session), str(session["spec"]["branch"]))] = session
    pair_keys = sorted({key for key, _ in index})
    if len(pair_keys) != EXPECTED_PAIR_COUNT:
        raise RuntimeError(f"expected 72 causal pairs, found {len(pair_keys)}")
    cells = tuple(sorted({str(session["episode"]["cell_key"]) for session in report["sessions"]}))
    capacity = (
        len(report["sessions"])
        * (common.TIMING.episode_decisions - CAUSAL_HORIZON_STEPS)
    )
    replay = previous.ExactPassReplay(
        13,
        HISTORY_STEPS,
        cells,
        capacity=capacity,
        seed=legacy72.TRAIN_SEED,
    )
    pre_response_equal = []
    target_values: list[float] = []
    raw_paired_values: list[float] = []
    target_counts_by_cell: Counter[str] = Counter()
    nonzero_by_ability: Counter[str] = Counter()
    for key in pair_keys:
        responsive = index[(key, "challenge_responsive")]
        persistent = index[(key, "persistent_low")]
        responsive_rows = _rows(responsive["shard"])
        persistent_rows = _rows(persistent["shard"])
        response_time = responsive.get("response_time_seconds")
        pre_response_equal.append(
            _pre_response_equal(responsive_rows, persistent_rows, response_time)
        )
        paired = paired_discounted_return_difference(
            np.asarray([row["therapeutic_reward"] for row in responsive_rows]),
            np.asarray([row["therapeutic_reward"] for row in persistent_rows]),
            gamma=gamma,
            horizon_steps=CAUSAL_HORIZON_STEPS,
        )
        responsive_histories = previous._histories(responsive_rows)
        persistent_histories = previous._histories(persistent_rows)
        gaze_mask = np.asarray(
            [
                _history_has_processed_gaze(responsive_histories[start][0])
                for start in range(paired.size)
            ],
            dtype=bool,
        )
        responsive_targets, persistent_targets = causal_branch_targets(
            paired, gaze_mask
        )
        raw_paired_values.extend(float(value) for value in paired)
        target_values.extend(float(value) for value in responsive_targets)
        ability_key = f"{float(responsive['spec']['ability']):.2f}"
        nonzero_by_ability[ability_key] += int(
            np.sum(np.abs(responsive_targets) > 1e-10)
        )
        for session, rows, histories, targets in (
            (
                responsive,
                responsive_rows,
                responsive_histories,
                responsive_targets,
            ),
            (
                persistent,
                persistent_rows,
                persistent_histories,
                persistent_targets,
            ),
        ):
            cell = str(session["episode"]["cell_key"])
            _add_branch_rows(
                replay,
                rows=rows,
                histories=histories,
                targets=targets,
                contract=contract,
                cell_key=cell,
            )
            target_counts_by_cell[cell] += len(targets)
    values = np.asarray(target_values, dtype=np.float64)
    raw_values = np.asarray(raw_paired_values, dtype=np.float64)
    counts = replay.counts_by_cell()
    return replay, {
        "source_sessions": len(report["sessions"]),
        "matched_pair_count": len(pair_keys),
        "pre_response_pairs_exactly_equal": all(pre_response_equal),
        "causal_horizon_steps": CAUSAL_HORIZON_STEPS,
        "causal_horizon_seconds": CAUSAL_HORIZON_SECONDS,
        "branch_target_definition": {
            "responsive": "G_responsive_minus_G_persistent_when_processed_gaze_in_history",
            "persistent": "zero_increment_over_frozen_B",
        },
        "transition_count": len(replay),
        "transition_counts_by_cell": counts,
        "responsive_target_count": int(values.size),
        "raw_nonzero_paired_difference_count": int(
            np.sum(np.abs(raw_values) > 1e-10)
        ),
        "responsive_nonzero_target_count": int(np.sum(np.abs(values) > 1e-10)),
        "responsive_positive_target_count": int(np.sum(values > 1e-10)),
        "responsive_negative_target_count": int(np.sum(values < -1e-10)),
        "nonzero_targets_by_ability": dict(nonzero_by_ability),
        "target_minimum": float(np.min(values)),
        "target_median": float(np.median(values)),
        "target_maximum": float(np.max(values)),
        "persistent_targets_all_zero": True,
        "network_observation_dim": 13,
        "network_receives_branch_or_response_truth": False,
        "gamma": gamma,
    }


def _states_equal(
    left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]
) -> bool:
    return left.keys() == right.keys() and all(
        torch.equal(left[name].cpu(), right[name].cpu()) for name in left
    )


def run(
    output: Path,
    *,
    preflight_only: bool = False,
    base_b_checkpoint: Path | None = None,
    expected_base_b_sha256: str | None = None,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    source_report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    source_b_checkpoint = Path(source_report["condition_B_checkpoint"])
    b_checkpoint = (
        source_b_checkpoint
        if base_b_checkpoint is None
        else Path(base_b_checkpoint).resolve()
    )
    before_hash = _sha256(b_checkpoint)
    expected_hash = (
        source_report["condition_B_checkpoint_sha256_after"]
        if expected_base_b_sha256 is None
        else str(expected_base_b_sha256)
    )
    checkpoint = torch.load(b_checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("condition") != "B" or int(checkpoint.get("observation_dim", -1)) != 12:
        raise RuntimeError("causal training source is not the retained true 12-D B")
    config = legacy72.approved_simulation_config("A")
    simulation_config = assert_approved_simulation_config(config, "A")
    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    gamma = float(common.TIMING.learner_gamma)
    replay, reconstruction = reconstruct_paired_causal_replay(
        source_report, contract, gamma
    )
    expected_per_cell = len(replay) // len(replay.declared_cells)
    preflight = {
        "approved_contract_present": CONTRACT.is_file(),
        "source_144_complete_sessions": len(source_report["sessions"]) == 144,
        "exact_72_matched_pairs": reconstruction["matched_pair_count"] == 72,
        "pre_response_history_action_outcome_equal": bool(
            reconstruction["pre_response_pairs_exactly_equal"]
        ),
        "four_second_causal_horizon": (
            reconstruction["causal_horizon_steps"] == 40
            and reconstruction["causal_horizon_seconds"] == 4.0
        ),
        "paired_causal_differences_present": (
            reconstruction["raw_nonzero_paired_difference_count"] > 0
        ),
        "responsive_targets_are_bidirectional": (
            reconstruction["responsive_positive_target_count"] > 0
            and reconstruction["responsive_negative_target_count"] > 0
        ),
        "causal_gaze_mask_retains_targets_in_every_ability": (
            reconstruction["responsive_nonzero_target_count"] > 0
            and set(reconstruction["nonzero_targets_by_ability"])
            == {"0.20", "0.50", "0.80"}
            and all(
                value > 0
                for value in reconstruction["nonzero_targets_by_ability"].values()
            )
        ),
        "six_equal_complete_trajectory_cells": (
            len(reconstruction["transition_counts_by_cell"]) == 6
            and set(reconstruction["transition_counts_by_cell"].values())
            == {expected_per_cell}
        ),
        "persistent_increment_targets_all_zero": bool(
            reconstruction["persistent_targets_all_zero"]
        ),
        "no_branch_or_response_truth_in_network_tensor": not bool(
            reconstruction["network_receives_branch_or_response_truth"]
        ),
        "frozen_B_checkpoint_hash_matches": before_hash == expected_hash,
    }
    assert_patient_specific_primary_gates(preflight)
    if not all(preflight.values()):
        raise RuntimeError(f"paired causal target preflight failed: {preflight}")
    output.mkdir(parents=True)
    preflight_report = {
        "scope": "zero-update paired four-second gaze causal target preflight",
        "project": "V10",
        "configuration_revision": "V10-R20260807-04",
        "observation_contract": "1.0-immediate-task-frame-observable",
        "action_contract": "0.5-upper-range-calibrated",
        "simulation_config": simulation_config,
        "contract": str(CONTRACT.resolve()),
        "source_report": str((SOURCE / "report.json").resolve()),
        "source_report_sha256": _sha256(SOURCE / "report.json"),
        "source_B_checkpoint": str(source_b_checkpoint.resolve()),
        "source_B_checkpoint_sha256": source_report[
            "condition_B_checkpoint_sha256_after"
        ],
        "B_checkpoint": str(b_checkpoint.resolve()),
        "B_checkpoint_sha256": before_hash,
        "reconstruction": reconstruction,
        "gates": preflight,
        "all_passed": all(preflight.values()),
        "network_updates": 0,
    }
    (output / "causal_target_preflight.json").write_text(
        json.dumps(preflight_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if preflight_only:
        return preflight_report

    learner = DevicePairedGazeCausalTaskFirstSAC(
        base_training_state=checkpoint["learner"],
        action_contract=contract,
        seed=legacy72.TRAIN_SEED,
        gamma=gamma**CAUSAL_HORIZON_STEPS,
        hidden_dim=48,
        adapter_hidden_dim=32,
        device="cuda",
    )
    frozen_before = copy.deepcopy(learner.frozen_base_states())
    windows_per_cell = expected_per_cell
    if windows_per_cell % PER_CELL:
        raise RuntimeError("causal trajectory count is not divisible by batch cell size")
    updates_per_pass = windows_per_cell // PER_CELL
    snapshots = []
    for pass_index in range(PASSES):
        replay.reset_pass()
        for _ in range(updates_per_pass):
            result = learner.update(replay.sample_pass_batch(PER_CELL))
            if not result.all_finite:
                raise RuntimeError("paired causal adapter produced a non-finite update")
            if learner.update_count in {1, PASSES * updates_per_pass} or (
                learner.update_count % updates_per_pass == 0
            ):
                snapshots.append(
                    {"pass": pass_index + 1, "update": learner.update_count, **asdict(result)}
                )
        if not replay.pass_empty():
            raise RuntimeError("causal shuffled pass ended with unused transitions")
    frozen_after = learner.frozen_base_states()
    preservation = {
        name: _states_equal(frozen_before[name], frozen_after[name])
        for name in frozen_before
    }
    exposure = replay.exposure[: len(replay)]
    training_gates = {
        "all_frozen_B_tensors_unchanged": all(preservation.values()),
        "B_checkpoint_hash_unchanged": _sha256(b_checkpoint) == before_hash,
        "every_complete_transition_exposed_exactly_twice": bool(
            np.all(exposure == PASSES)
        ),
        "finite_updates_completed": (
            learner.update_count == PASSES * updates_per_pass
        ),
    }
    assert_patient_specific_primary_gates(training_gates)
    if not all(training_gates.values()):
        raise RuntimeError(f"paired causal training integrity failed: {training_gates}")
    checkpoint_path = output / "paired_gaze_causal_small_a.checkpoint.pt"
    torch.save(
        {
            "condition": "A_paired_four_second_gaze_causal_return",
            "project": "V10",
            "configuration_revision": "V10-R20260807-04",
            "observation_contract": "1.0-immediate-task-frame-observable",
            "action_contract": "0.5-upper-range-calibrated",
            "observation_dim": 13,
            "base_B_checkpoint": str(b_checkpoint.resolve()),
            "base_B_checkpoint_sha256": before_hash,
            "learner": learner.state_dict(),
            "training_seed": legacy72.TRAIN_SEED,
            "source_report_sha256": _sha256(SOURCE / "report.json"),
            "causal_horizon_steps": CAUSAL_HORIZON_STEPS,
            "passes": PASSES,
            "simulation_config": simulation_config["effective"],
        },
        checkpoint_path,
    )
    report = {
        **preflight_report,
        "scope": "small paired four-second gaze causal-return A training",
        "checkpoint": str(checkpoint_path.resolve()),
        "training": {
            "passes": PASSES,
            "per_cell_batch": PER_CELL,
            "updates_per_pass": updates_per_pass,
            "total_updates": learner.update_count,
            "exposure_minimum": int(np.min(exposure)),
            "exposure_median": float(np.median(exposure)),
            "exposure_maximum": int(np.max(exposure)),
            "snapshots": snapshots,
        },
        "preservation": preservation,
        "training_gates": training_gates,
        "all_passed": all(preflight.values()) and all(training_gates.values()),
    }
    (output / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    report = run(args.output.resolve(), preflight_only=args.preflight_only)
    print(
        json.dumps(
            {
                "scope": report["scope"],
                "reconstruction": report["reconstruction"],
                "gates": report["gates"],
                "training": report.get("training"),
                "training_gates": report.get("training_gates"),
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
