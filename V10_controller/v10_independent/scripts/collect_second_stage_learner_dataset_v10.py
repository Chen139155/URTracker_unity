"""Collect a candidate-only second-stage response dataset and audit it."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_candidates.second_stage_dataset import (  # noqa: E402
    collect_second_stage_response_dataset,
    load_second_stage_response_dataset,
    save_second_stage_response_dataset,
)
from v10_env.config import V10EnvConfig  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--group-offset", type=int, default=0)
    parser.add_argument("--seed-namespace", type=int, required=True)
    parser.add_argument("--phase-offset-rad", type=float, default=0.0)
    parser.add_argument("--purpose", choices=("smoke", "train", "validation"), required=True)
    args = parser.parse_args()
    if args.groups <= 0 or args.group_offset < 0:
        raise ValueError("groups must be positive and group-offset non-negative")

    protected_paths = {
        "default_config": ROOT / "configs" / "v10_default.yaml",
        "default_environment": ROOT / "src" / "v10_env" / "env.py",
        "default_patient": ROOT / "src" / "v10_env" / "patient.py",
        "default_reward": ROOT / "src" / "v10_env" / "reward.py",
        "action_contract": ROOT / "src" / "v10_bridge" / "action_contract.py",
        "observation_contract": ROOT / "src" / "v10_bridge" / "observation_contract.py",
    }
    hashes_before = {name: _sha256(path) for name, path in protected_paths.items()}
    base = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    config = replace(base, episode_seconds=6.0)
    dataset = collect_second_stage_response_dataset(
        config=config,
        group_indices=range(args.group_offset, args.group_offset + args.groups),
        seed_namespace=args.seed_namespace,
        low_recruitment_fractions=(0.25, 0.50, 0.75),
        abilities=(0.20, 0.50, 0.80),
        initial_phases_rad=tuple(
            args.phase_offset_rad + value
            for value in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
        ),
        event_onset_seconds=2.0,
        response_checkpoint_seconds=3.12,
        action_seconds=0.50,
        followup_seconds=0.50,
        comparison_range_m=0.050,
    )
    save_second_stage_response_dataset(dataset, args.dataset)
    reloaded = load_second_stage_response_dataset(args.dataset)
    residual_grid = np.asarray(
        [-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.00],
        dtype=np.float64,
    )
    reloaded.validate(residual_grid)
    state_action_counts = np.asarray(
        [np.sum(reloaded.state_ids == state_id) for state_id in np.unique(reloaded.state_ids)]
    )
    pair_profile_counts = np.asarray(
        [
            len(set(np.asarray(reloaded.profile_names)[reloaded.pair_ids == pair_id]))
            for pair_id in np.unique(reloaded.pair_ids)
        ]
    )
    feasible_by_state = np.asarray(
        [
            np.any(
                reloaded.maximum_tracking_errors_m[reloaded.state_ids == state_id]
                <= 0.050
            )
            for state_id in np.unique(reloaded.state_ids)
        ]
    )
    hashes_after = {name: _sha256(path) for name, path in protected_paths.items()}
    gates = {
        "requested_group_count_present": reloaded.independent_group_count == args.groups,
        "at_least_one_comparable_pair_per_group": reloaded.pair_count >= args.groups,
        "every_state_has_seven_actions": bool(np.all(state_action_counts == 7)),
        "every_pair_has_both_profiles": bool(np.all(pair_profile_counts == 2)),
        "every_state_has_comparison_range_action": bool(np.all(feasible_by_state)),
        "all_returns_finite": bool(np.all(np.isfinite(reloaded.discounted_returns))),
        "no_numerical_failure": not bool(np.any(reloaded.numerical_failure)),
        "no_robot_force_limit": not bool(np.any(reloaded.robot_force_limited)),
        "round_trip_preserves_sample_count": reloaded.sample_count == dataset.sample_count,
        "default_files_unchanged": hashes_before == hashes_after,
    }
    report = {
        "scope": "second_stage_held_out_learner_dataset_collection",
        "project": "V10",
        "configuration_revision": "V10-R20260802-03",
        "registration": "docs/V10_SECOND_STAGE_HELD_OUT_LEARNER_CONTRACT.md",
        "purpose": args.purpose,
        "eligible_for_formal_train_or_validation": args.purpose != "smoke",
        "seed_namespace": args.seed_namespace,
        "phase_offset_rad": args.phase_offset_rad,
        "initial_phases_rad": sorted(
            set(float(value) for value in reloaded.initial_phases_rad)
        ),
        "group_indices": sorted(set(reloaded.group_indices.tolist())),
        "group_seeds": sorted(set(reloaded.group_seeds.tolist())),
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": _sha256(args.dataset),
        "sample_count": reloaded.sample_count,
        "state_count": reloaded.state_count,
        "pair_count": reloaded.pair_count,
        "action_count_per_state": sorted(set(state_action_counts.tolist())),
        "checkpoint_tracking_error_m": {
            "minimum": float(np.min(reloaded.checkpoint_tracking_errors_m)),
            "median": float(np.median(reloaded.checkpoint_tracking_errors_m)),
            "maximum": float(np.max(reloaded.checkpoint_tracking_errors_m)),
        },
        "return": {
            "minimum": float(np.min(reloaded.discounted_returns)),
            "median": float(np.median(reloaded.discounted_returns)),
            "maximum": float(np.max(reloaded.discounted_returns)),
        },
        "training_started": False,
        "critic_started": False,
        "actor_started": False,
        "online_sac_steps": 0,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "collector smoke authorizes formal disjoint group collection"
            if args.purpose == "smoke" and all(gates.values())
            else "dataset passes preregistered pre-fit gates"
            if all(gates.values())
            else "stop before critic fitting"
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.report)
    print(json.dumps(report, indent=2))
    if not report["all_gates_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
