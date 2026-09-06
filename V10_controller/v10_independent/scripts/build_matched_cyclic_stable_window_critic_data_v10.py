"""Build weighted stable-window data from matched cyclic training replay."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import CONFIGURATION_REVISION  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.matched_cyclic_critic import (  # noqa: E402
    build_matched_cyclic_critic_dataset,
)


def _weight_spread(
    weights: np.ndarray, keys: np.ndarray
) -> dict[str, float | int]:
    totals = np.asarray([
        np.sum(weights[keys == key]) for key in np.unique(keys)
    ])
    return {
        "group_count": int(len(totals)),
        "minimum": float(np.min(totals)),
        "maximum": float(np.max(totals)),
        "maximum_minus_minimum": float(np.max(totals) - np.min(totals)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--source", type=Path,
        default=ROOT / "reports"
        / "E1_MATCHED_CYCLIC_COMPLETE_SESSION_REPLAY_TRAIN_FULL.npz",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "reports"
        / "E1_MATCHED_CYCLIC_STABLE_WINDOW_CRITIC_TRAIN_DATASET.npz",
    )
    parser.add_argument(
        "--report", type=Path,
        default=ROOT / "reports"
        / "E1_MATCHED_CYCLIC_STABLE_WINDOW_CRITIC_DATASET_BUILD.json",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".manifest.json").exists():
        raise FileExistsError(f"Critic dataset already exists: {args.output}")
    if args.report.exists():
        raise FileExistsError(f"build report already exists: {args.report}")
    with np.load(args.source, allow_pickle=False) as payload:
        replay = {name: payload[name] for name in payload.files}
    dataset = build_matched_cyclic_critic_dataset(
        replay,
        config=V10EnvConfig.from_yaml(args.config),
        source_path=args.source,
    )
    summary = dataset.validate()
    artifacts = dataset.save(args.output)
    weights = dataset.arrays["sample_weights"].astype(np.float64)
    bases = dataset.arrays["base_scenario_ids"].astype(np.int64)
    base_rotation_keys = (
        bases * 10 + dataset.arrays["schedule_rotations"].astype(np.int64)
    )
    gates = {
        "all_source_episodes_contribute": summary["episode_count"] == 2688,
        "all_base_scenarios_contribute": summary["base_scenario_count"] == 384,
        "sample_weights_sum_to_one": bool(np.isclose(np.sum(weights), 1.0)),
        "base_scenarios_are_equal_weight": (
            _weight_spread(weights, bases)["maximum_minus_minimum"] < 1e-12
        ),
        "rotations_are_equal_weight_within_base": (
            _weight_spread(weights, base_rotation_keys)["maximum_minus_minimum"]
            < 1e-12
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "matched cyclic stable-window Critic data build",
        "simulator_steps": 0,
        "optimizer_steps": 0,
        "critic_updates": 0,
        "actor_updates": 0,
        "sac_updates": 0,
        "artifacts": artifacts,
        "summary": summary,
        "base_weight_spread": _weight_spread(weights, bases),
        "base_rotation_weight_spread": _weight_spread(
            weights, base_rotation_keys
        ),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
