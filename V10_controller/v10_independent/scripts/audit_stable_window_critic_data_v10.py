"""Read-only audit of four-block stable-action Critic targets."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig


STRATUM_NAMES = ("constrained_exploration", "fixed_zero_reference")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {name: payload[name] for name in payload.files}


def _stats(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(np.min(array)),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
        "standard_deviation": float(np.std(array)),
    }


def _extract_windows(
    arrays: dict[str, np.ndarray],
    *,
    window_blocks: int,
    macro_gamma: float,
) -> dict[str, np.ndarray]:
    starts: list[int] = []
    targets: list[float] = []
    run_keys: list[int] = []
    episode_ids = arrays["episode_ids"].astype(np.int64)
    actions = arrays["commanded_actions"][:, 0].astype(np.float64)
    rewards = arrays["rewards"].astype(np.float64)
    discounts = macro_gamma ** np.arange(window_blocks, dtype=np.float64)
    for episode_id in np.unique(episode_ids):
        indices = np.flatnonzero(episode_ids == episode_id)
        for offset in range(len(indices) - window_blocks + 1):
            window = indices[offset : offset + window_blocks]
            if not np.allclose(
                actions[window], actions[window[0]], rtol=0.0, atol=1e-6
            ):
                continue
            starts.append(int(window[0]))
            targets.append(float(np.sum(discounts * rewards[window])))
            run_keys.append(
                (int(episode_id) << 16)
                + int(arrays["action_run_ids"][window[0]])
            )
    start_array = np.asarray(starts, dtype=np.int64)
    return {
        "indices": start_array,
        "targets": np.asarray(targets, dtype=np.float64),
        "run_keys": np.asarray(run_keys, dtype=np.int64),
    }


def _summarize(
    arrays: dict[str, np.ndarray],
    *,
    config: V10EnvConfig,
) -> dict[str, Any]:
    required = {
        "observations", "commanded_actions", "rewards", "episode_ids",
        "step_indices", "abilities", "participation_low", "gaze_grade_codes",
        "action_run_ids", "collection_stratum_codes",
        "episode_collection_stratum_codes",
        "episode_gaze_source_sequence_indices", "block_discount_to_next_state",
    }
    missing = required - set(arrays)
    if missing:
        raise ValueError(f"stable-window replay is missing: {sorted(missing)}")
    macro_gamma = float(np.mean(arrays["block_discount_to_next_state"]))
    decision_seconds = float(config.outer_dt * np.mean(arrays["block_outer_step_count"]))
    window_blocks = int(np.ceil(
        config.visual_motor.graded_response_half_time_seconds / decision_seconds
    ))
    windows = _extract_windows(
        arrays, window_blocks=window_blocks, macro_gamma=macro_gamma
    )
    indices = windows["indices"]
    targets = windows["targets"]
    if len(indices) == 0:
        raise ValueError("no stable Critic target windows were found")

    contract = ActionContract(config.action_profile)
    residual = np.asarray([
        contract.normalized_to_residual([value])[0]
        for value in arrays["commanded_actions"][indices, 0]
    ])
    categories = np.where(
        residual < -1e-12, -1, np.where(residual > 1e-12, 1, 0)
    )
    category_names = {-1: "lower", 0: "reference", 1: "higher"}
    strata = arrays["collection_stratum_codes"][indices].astype(np.int64)
    episodes = arrays["episode_ids"][indices].astype(np.int64)

    category_summary = {}
    for code, name in category_names.items():
        mask = categories == code
        category_summary[name] = {
            "sample_count": int(np.sum(mask)),
            "episode_count": int(len(np.unique(episodes[mask]))),
            "target": _stats(targets[mask]) if np.any(mask) else None,
        }
    stratum_summary = {}
    for code, name in enumerate(STRATUM_NAMES):
        mask = strata == code
        stratum_summary[name] = {
            "sample_count": int(np.sum(mask)),
            "sample_fraction": float(np.mean(mask)),
            "episode_count": int(len(np.unique(episodes[mask]))),
            "target": _stats(targets[mask]) if np.any(mask) else None,
        }

    fine_coverage: dict[str, dict[str, int]] = {}
    abilities = arrays["abilities"][indices].astype(np.float64)
    participation = arrays["participation_low"][indices]
    abnormal = arrays["gaze_grade_codes"][indices] > 0
    for ability in sorted(np.unique(abilities)):
        for low in (False, True):
            for gaze_abnormal in (False, True):
                mask = (
                    np.isclose(abilities, ability)
                    & (participation == low)
                    & (abnormal == gaze_abnormal)
                )
                key = (
                    f"ability_{ability:.2f}__"
                    f"participation_{'low' if low else 'high'}__"
                    f"gaze_{'abnormal' if gaze_abnormal else 'normal'}"
                )
                fine_coverage[key] = {
                    "sample_count": int(np.sum(mask)),
                    "lower_count": int(np.sum(mask & (categories < 0))),
                    "reference_count": int(np.sum(mask & (categories == 0))),
                    "higher_count": int(np.sum(mask & (categories > 0))),
                }

    run_keys, run_counts = np.unique(windows["run_keys"], return_counts=True)
    del run_keys
    fixed_mask = arrays["collection_stratum_codes"] == 1
    fixed_commands = arrays["commanded_actions"][fixed_mask]
    possible_windows = 0
    for episode_id in np.unique(arrays["episode_ids"]):
        count = int(np.sum(arrays["episode_ids"] == episode_id))
        possible_windows += max(0, count - window_blocks + 1)
    gates = {
        "observation_dimension_is_14": arrays["observations"].shape[1] == 14,
        "action_dimension_is_1": arrays["commanded_actions"].shape[1] == 1,
        "all_targets_finite": bool(np.all(np.isfinite(targets))),
        "every_window_has_four_blocks": window_blocks == 4,
        "all_fixed_reference_commands_are_zero": bool(
            len(fixed_commands) > 0
            and np.allclose(fixed_commands, 0.0, rtol=0.0, atol=1e-7)
        ),
        "both_strata_present": set(np.unique(strata).tolist()) == {0, 1},
        "every_episode_contributes_a_window": (
            len(np.unique(episodes)) == len(np.unique(arrays["episode_ids"]))
        ),
        "all_nonempty_fine_cells_have_three_action_categories": all(
            row["sample_count"] == 0
            or all(row[name] > 0 for name in (
                "lower_count", "reference_count", "higher_count"
            ))
            for row in fine_coverage.values()
        ),
    }
    return {
        "transition_count": int(len(arrays["rewards"])),
        "episode_count": int(len(np.unique(arrays["episode_ids"]))),
        "decision_interval_seconds": decision_seconds,
        "response_half_time_seconds": float(
            config.visual_motor.graded_response_half_time_seconds
        ),
        "target_window_blocks": window_blocks,
        "target_window_seconds": window_blocks * decision_seconds,
        "macro_discount_gamma": macro_gamma,
        "eligible_window_count": int(len(indices)),
        "possible_within_episode_window_count": int(possible_windows),
        "eligible_window_fraction": float(len(indices) / possible_windows),
        "eligible_episode_count": int(len(np.unique(episodes))),
        "eligible_action_run_count": int(len(run_counts)),
        "windows_per_action_run": _stats(run_counts),
        "target_distribution": _stats(targets),
        "action_category_summary": category_summary,
        "stratum_summary": stratum_summary,
        "fine_cell_coverage": fine_coverage,
        "gaze_source_trials": sorted(set(
            int(value)
            for value in arrays["episode_gaze_source_sequence_indices"]
        )),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def _markdown(report: dict[str, Any]) -> str:
    train = report["train"]
    validation = report["validation"]
    return f"""# E1 stable-window Critic data audit

Date: 2026-08-04

## Scope

Read-only audit. Simulator, Critic, Actor, optimizer, and SAC steps were all
zero. The patient, gaze, reward, observation, and action mechanisms were not
changed.

## Stable target support

- The candidate target uses {train['target_window_blocks']} unchanged 0.5 s
  blocks ({train['target_window_seconds']:.1f} s), beyond the registered
  {train['response_half_time_seconds']:.3f} s response half time.
- Training provides {train['eligible_window_count']} eligible windows from
  {train['eligible_episode_count']} complete episodes; validation provides
  {validation['eligible_window_count']} windows from
  {validation['eligible_episode_count']} episodes.
- Eligible fractions are {100 * train['eligible_window_fraction']:.2f}% and
  {100 * validation['eligible_window_fraction']:.2f}% of all within-episode
  four-block starts.

## Provenance and dependence

- Fixed-reference window fractions are
  {100 * train['stratum_summary']['fixed_zero_reference']['sample_fraction']:.2f}%
  in training and
  {100 * validation['stratum_summary']['fixed_zero_reference']['sample_fraction']:.2f}%
  in validation.
- Windows overlap and multiple windows come from one action run. They must not
  be treated as independent patient cases. Model selection must keep complete
  episodes and paired scenario provenance in one group.
- Raw uniform sampling would reproduce the deliberately augmented coverage
  mixture, not clinical prevalence. The Critic contract must specify stratum
  and action-category sampling explicitly.

## Result

- Training gates passed: **{train['all_gates_passed']}**.
- Validation gates passed: **{validation['all_gates_passed']}**.
- Gaze-source separation passed:
  **{report['cross_split_gates']['gaze_sources_disjoint']}**.
- Stable-window Critic data ready:
  **{report['findings']['stable_window_critic_data_ready']}**.

This result authorizes a Critic sampling/model contract only. It does not
authorize a Critic fit, Actor fit, or SAC update.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "reports"
        / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_TRAIN_REFERENCE_AUGMENTED_FULL.npz",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=ROOT / "reports"
        / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_VALIDATION_2GROUP_REFERENCE_AUGMENTED_FULL.npz",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "reports" / "E1_STABLE_WINDOW_CRITIC_DATA_AUDIT.json",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=ROOT / "reports" / "E1_STABLE_WINDOW_CRITIC_DATA_AUDIT.md",
    )
    args = parser.parse_args()
    config = V10EnvConfig.from_yaml(args.config)
    train = _summarize(_load(args.train), config=config)
    validation = _summarize(_load(args.validation), config=config)
    cross_split = {
        "gaze_sources_disjoint": not bool(
            set(train["gaze_source_trials"]) & set(validation["gaze_source_trials"])
        )
    }
    findings = {
        "stable_window_critic_data_ready": bool(
            train["all_gates_passed"]
            and validation["all_gates_passed"]
            and all(cross_split.values())
        ),
        "raw_uniform_sampling_represents_clinical_prevalence": False,
        "grouped_episode_model_selection_required": True,
        "critic_fit_authorized": False,
        "actor_or_sac_authorized": False,
    }
    source_paths = (
        args.config.resolve(), args.train.resolve(), args.validation.resolve(),
        Path(__file__).resolve(),
        ROOT / "docs" / "V10_STABLE_WINDOW_CRITIC_DATA_AUDIT_CONTRACT.md",
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "stable four-block Critic target data audit",
        "simulator_steps": 0,
        "optimizer_steps": 0,
        "critic_updates": 0,
        "actor_updates": 0,
        "sac_updates": 0,
        "train": train,
        "validation": validation,
        "cross_split_gates": cross_split,
        "findings": findings,
        "source_hashes": {str(path): _sha256(path) for path in source_paths},
    }
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "json": str(args.output_json),
        "markdown": str(args.output_markdown),
        "findings": findings,
        "train": {
            "eligible_windows": train["eligible_window_count"],
            "eligible_fraction": train["eligible_window_fraction"],
            "action_categories": train["action_category_summary"],
            "strata": train["stratum_summary"],
            "gates": train["gates"],
        },
        "validation": {
            "eligible_windows": validation["eligible_window_count"],
            "eligible_fraction": validation["eligible_window_fraction"],
            "action_categories": validation["action_category_summary"],
            "strata": validation["stratum_summary"],
            "gates": validation["gates"],
        },
        "cross_split_gates": cross_split,
    }, indent=2))


if __name__ == "__main__":
    main()
