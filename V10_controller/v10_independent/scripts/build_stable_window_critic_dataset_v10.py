"""Build frozen four-block Critic targets from audited complete sessions."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import CONFIGURATION_REVISION
from v10_env.config import V10EnvConfig
from v10_policy.stable_window_critic import build_stable_window_critic_dataset


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {name: payload[name] for name in payload.files}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train-source",
        type=Path,
        default=ROOT / "reports"
        / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_TRAIN_REFERENCE_AUGMENTED_FULL.npz",
    )
    parser.add_argument(
        "--validation-source",
        type=Path,
        default=ROOT / "reports"
        / "E1_CONSTRAINED_COMPLETE_SESSION_REPLAY_VALIDATION_2GROUP_REFERENCE_AUGMENTED_FULL.npz",
    )
    args = parser.parse_args()
    config = V10EnvConfig.from_yaml(args.config)
    train = build_stable_window_critic_dataset(
        _load(args.train_source),
        config=config,
        split="train",
        source_path=args.train_source,
    )
    validation = build_stable_window_critic_dataset(
        _load(args.validation_source),
        config=config,
        split="validation",
        source_path=args.validation_source,
    )
    train_path = ROOT / "reports" / "E1_STABLE_WINDOW_CRITIC_TRAIN_DATASET.npz"
    validation_path = (
        ROOT / "reports" / "E1_STABLE_WINDOW_CRITIC_VALIDATION_DATASET.npz"
    )
    train_artifacts = train.save(train_path)
    validation_artifacts = validation.save(validation_path)
    train_summary = train.validate()
    validation_summary = validation.validate()
    train_roots = set(train.arrays["root_seeds"].tolist())
    validation_roots = set(validation.arrays["root_seeds"].tolist())
    gates = {
        "train_validation_root_seeds_disjoint": not bool(
            train_roots & validation_roots
        ),
        "train_has_four_phase_groups": len(np.unique(
            np.round(train.arrays["initial_phases_rad"], 6)
        )) == 4,
        "validation_has_four_phase_groups": len(np.unique(
            np.round(validation.arrays["initial_phases_rad"], 6)
        )) == 4,
        "train_strata_each_weigh_half": all(
            np.isclose(value, 0.5)
            for value in train_summary["stratum_weights"].values()
        ),
        "validation_strata_each_weigh_half": all(
            np.isclose(value, 0.5)
            for value in validation_summary["stratum_weights"].values()
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "frozen stable-window Critic dataset build",
        "simulator_steps": 0,
        "optimizer_steps": 0,
        "critic_updates": 0,
        "actor_updates": 0,
        "sac_updates": 0,
        "train": {"artifacts": train_artifacts, **train_summary},
        "validation": {"artifacts": validation_artifacts, **validation_summary},
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    report_path = ROOT / "reports" / "E1_STABLE_WINDOW_CRITIC_DATASET_BUILD.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "report": str(report_path),
        "train": train_summary,
        "validation": validation_summary,
        "gates": gates,
        "all_gates_passed": report["all_gates_passed"],
    }, indent=2))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
