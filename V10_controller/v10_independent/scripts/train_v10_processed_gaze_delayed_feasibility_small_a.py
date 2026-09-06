"""Run the approved processed-gaze-only delayed-feasibility correction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_gaze_delayed_feasibility_small_a as base  # noqa: E402
from v10_candidates.processed_delayed_feasible_gaze_task_first_sac import (  # noqa: E402
    DeviceProcessedDelayedFeasibleGazeTaskFirstSAC,
)


CONTRACT = (
    ROOT
    / "docs"
    / "V10_PROCESSED_GAZE_DELAYED_FEASIBILITY_CORRECTION_CONTRACT.md"
)
OUTPUT_DEFAULT = (
    ROOT / "reports" / "GAZE_PROCESSED_DELAYED_FEASIBILITY_SMALL_A_20260814"
)


def run(output: Path) -> dict:
    base.CONTRACT = CONTRACT
    base.DeviceDelayedFeasibleGazeTaskFirstSAC = (
        DeviceProcessedDelayedFeasibleGazeTaskFirstSAC
    )
    base.CHECKPOINT_FILENAME = (
        "processed_gaze_delayed_feasibility_small_a.checkpoint.pt"
    )
    base.CONDITION_NAME = "A_processed_gaze_delayed_feasible_paired_causal"
    base.SCOPE_NAME = "small A-only processed-gaze delayed-feasibility training"
    return base.run(output)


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
