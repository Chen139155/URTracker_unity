"""Train the processed-gaze delayed twins on all four declared phases."""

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


CONTRACT = ROOT / "docs" / "V10_FOUR_PHASE_GAZE_HOLD_PREEMPTION_CONTRACT.md"
SOURCE = (
    ROOT
    / "reports"
    / "GAZE_FOUR_PHASE_QUALIFIED_COVERAGE_TRAINING_SOURCE_20260814"
)
OUTPUT_DEFAULT = ROOT / "reports" / "GAZE_FOUR_PHASE_PROCESSED_SMALL_A_20260814"


def run(output: Path) -> dict:
    base.CONTRACT = CONTRACT
    base.SOURCE = SOURCE
    base.DeviceDelayedFeasibleGazeTaskFirstSAC = (
        DeviceProcessedDelayedFeasibleGazeTaskFirstSAC
    )
    base.EXPECTED_SESSIONS = 288
    base.EXPECTED_TRANSITIONS = 60_480
    base.EXPECTED_PER_CELL = 10_080
    base.CHECKPOINT_FILENAME = "four_phase_processed_gaze_small_a.checkpoint.pt"
    base.CONDITION_NAME = "A_four_phase_processed_gaze_delayed_feasible"
    base.SCOPE_NAME = "four-phase processed-gaze delayed-feasibility small training"
    return base.run(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(
        json.dumps(
            {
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
